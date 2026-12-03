"""Audit the D12 split and fit action statistics using training jobs only."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from rmind.scripts.d12_fm_config import configure_cameras, dataset_overrides

ACTION_ORDER = ["traction", "steering", "fork1"]
_WORKER = {}  # per worker process: the split's builder, positioner, windower; the cameras


def _init_worker(stage_funcs: list, cameras: list) -> None:
    _WORKER["stages"] = [instantiate(func) for func in stage_funcs]
    _WORKER["cameras"] = cameras


def _inspect_job(task: tuple) -> tuple:
    """One job: its rows, windows and frame files checked; its audit entry and actions.

    Raises:
        ValueError: on null or nonfinite actions, or a missing frame.
    """
    job, split = task
    builder, positioner, windower = _WORKER["stages"]
    rows = builder(job_dir=job)
    positioned = positioner(row_table=rows)
    samples = windower(frames=positioned)
    if rows.select(ACTION_ORDER).null_count().to_numpy().sum():
        msg = f"null actions in {job}"
        raise ValueError(msg)
    actions = rows.select(ACTION_ORDER).to_numpy()
    if not np.isfinite(actions).all():
        msg = f"nonfinite actions in {job}"
        raise ValueError(msg)
    for camera in _WORKER["cameras"]:
        indices = samples[f"{camera}/frame_idx"].to_numpy()
        for frame_index in np.unique(indices):
            image = job / camera / "frames/256x144" / f"{frame_index:06d}.jpg"
            if not image.is_file():
                msg = f"missing image: {image}"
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
        "mcap_bytes": (job / "data_for_training.mcap").stat().st_size,
    }
    return audit, actions


def main() -> None:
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
        help="jobs inspected at once, one process each (message decoding holds the GIL: threads don't scale)",
    )
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    config_dir = Path(__file__).resolve().parents[3] / "config"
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
            ],
        )
    configure_cameras(config, arguments.camera_layout)
    if arguments.data_root:
        config.paths.d12 = str(arguments.data_root.resolve())
    splits = {}
    for split in ("train", "val"):
        dataset = config.datamodule[split].dataset
        splits[split] = [Path(path) for path in dataset.samples.inputs.job_dir]
    if set(splits["train"]) & set(splits["val"]):
        msg = "training and validation jobs overlap"
        raise ValueError(msg)
    manifest = {"action_order": ACTION_ORDER, "jobs": []}
    train_actions = []
    for split, jobs in splits.items():
        stages = config.datamodule[split].dataset.samples.pipeline.functions
        stage_funcs = [
            OmegaConf.to_container(stage.func, resolve=True) for stage in stages[:3]
        ]
        # each worker's native pools (polars, rayon) default to every core: n workers x all cores thrashes the host
        for var in ("POLARS_MAX_THREADS", "RAYON_NUM_THREADS"):
            os.environ.setdefault(var, "2")
        with ProcessPoolExecutor(
            max_workers=arguments.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(stage_funcs, list(config.cameras)),
        ) as pool:
            for audit, actions in pool.map(
                _inspect_job, [(job, split) for job in jobs]
            ):
                manifest["jobs"].append(audit)
                if split == "train":
                    train_actions.append(actions)
    actions = np.concatenate(train_actions).astype(np.float64)
    statistics = {
        "action_mean": actions.mean(axis=0).tolist(),
        "action_std": actions.std(axis=0).clip(1e-3).tolist(),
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


if __name__ == "__main__":
    main()
