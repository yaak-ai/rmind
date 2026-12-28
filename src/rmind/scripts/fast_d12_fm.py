"""Prepare and train a D12 FM policy in one command, on cached tables and patches.

    python -m rmind.scripts.fast_d12_fm --dataset <dir> --preset experiment --name <name>

`<dir>/jobs.yaml` holds the data values of `d12_fm_sim_train.yaml` (d12_sim: train_jobs,
val_jobs), `<dir>/jobs` the job directories or links to them. Writes the checkpoints, the
resolved configuration and `meta.json` to `<output-root>/<name>`. Trailing arguments are
Hydra overrides after the preset's.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Timer

from rmind.scripts import prepare_d12_fm, train_d12_fm
from rmind.scripts.d12_fm_config import BATCH_SIZE, CAMERA_LAYOUTS, FORK_ENTRY, PRESETS

SOURCE = Path(__file__).resolve().parents[3]
MODELS = Path("/nasa/team-space/nikita/ml1023/fast/models")


def render_config(values: Path, cameras: tuple[str, ...], output: Path) -> None:
    """The repository's configuration with the dataset templates rendered for `values` and
    `cameras`."""
    shutil.copytree(
        SOURCE / "config",
        output,
        ignore=shutil.ignore_patterns("_templates"),
        dirs_exist_ok=True,
    )
    subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [  # ruff: ignore[start-process-with-partial-path]
            "ytt",
            f"--file={SOURCE / 'config/_templates'}",
            f"--output-files={output}",
            "--output=yaml",
            "--ignore-unknown-comments",
            "--strict",
            f"--data-values-file={values}",
            f"--data-value-yaml=d12_sim.cameras={json.dumps(cameras)}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def git(*arguments: str) -> str:
    command = ["git", *arguments]
    return subprocess.check_output(command, cwd=SOURCE, text=True).strip()  # ruff: ignore[subprocess-without-shell-equals-true]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--preset", choices=PRESETS, default="experiment")
    parser.add_argument("--output-root", type=Path, default=MODELS)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/rmind_d12")
    parser.add_argument(
        "--online",
        action="store_true",
        help="encode (and randomly augment) the images while training",
    )
    parser.add_argument("--augmented-copies", type=int, default=0)
    parser.add_argument(
        "--camera-layout",
        choices=CAMERA_LAYOUTS,
        default="forward",
        help="the cameras the policy sees (`CAMERA_LAYOUTS`)",
    )
    parser.add_argument(
        "--fork-entry",
        nargs="?",
        const="always",
        choices=FORK_ENTRY,
        help="from which end of the pallet the forks go in, as an input: always (the "
        "default) or until the first lift above 300 mm",
    )
    parser.add_argument(
        "--wheel-angle",
        action="store_true",
        help="the measured drive wheel angle (`linde/wheel_angle`) as an input",
    )
    parser.add_argument(
        "--route-hint",
        nargs="?",
        const=True,
        type=float,
        metavar="AHEAD_M",
        help="the route's next reversal and the current leg's direction as an input (far_train/ROUTE_HINT_SPEC.md), or "
        "where the route is this many metres further on",
    )
    parser.add_argument(
        "--ego-noise",
        action="store_true",
        help="train on wrong truck poses, as Ariadne gives them (`rmind.data.d12_ego_noise`)",
    )
    parser.add_argument(
        "--standing-start",
        type=int,
        help="train also on a truck that has stood for this many raw frames (30 Hz) "
        "before each job; the steps of --passes do not count these windows",
    )
    parser.add_argument(
        "--init",
        type=Path,
        help="start from this checkpoint's weights (a fine-tune; the model's options must be the same)",
    )
    parser.add_argument(
        "--passes",
        type=float,
        help="train this many passes over the windows instead of the preset's steps",
    )
    parser.add_argument("overrides", nargs="*")
    arguments = parser.parse_args()
    started = time.monotonic()
    os.umask(0o002)
    output = arguments.output_root / arguments.name
    output.mkdir(parents=True)
    horizon, preset = PRESETS[arguments.preset]
    dataset = arguments.dataset.resolve()
    tables = str(arguments.cache / "tables")
    config = str(output / "config")
    meta = {
        "name": arguments.name,
        "preset": arguments.preset,
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "command": sys.argv,
        "git": {"rmind": git("rev-parse", "HEAD"), "dirty": git("status", "--short")},
        "inputs": {"dataset": str(dataset), "jobs": str((dataset / "jobs").resolve())},
        "features": "online" if arguments.online else "cached",
        "augmented_copies": arguments.augmented_copies,
        "action_horizon": horizon,
        "init": str(arguments.init.resolve()) if arguments.init else None,
    }

    render_config(
        dataset / "jobs.yaml",
        CAMERA_LAYOUTS[arguments.camera_layout],
        output / "config",
    )
    prepare_d12_fm.main([
        f"--output={output}",
        f"--horizon={horizon}",
        f"--camera-layout={arguments.camera_layout}",
        "--datamodule=palletjack/d12_fm_sim",
        f"--data-root={dataset / 'jobs'}",
        f"--config-dir={config}",
        f"--table-cache={tables}",
        "+frame_repeat=3",
        *([f"+include_route_hint={str(arguments.route_hint).lower()}"] if arguments.route_hint else []),   # the same row tables as the training's
    ])
    prepared = time.monotonic()
    audit = json.loads((output / "audit.json").read_text())
    if arguments.passes:
        windows = sum(
            job["windows"] for job in audit["jobs"] if job["split"] == "train"
        )
        preset += (f"lr_total_steps={round(arguments.passes * windows / BATCH_SIZE)}",)
    trainer = train_d12_fm.main([
        f"--run-dir={output}",
        "--goal-heading",
        *([f"--fork-entry={arguments.fork_entry}"] if arguments.fork_entry else []),
        *(["--wheel-angle"] if arguments.wheel_angle else []),
        *(["--route-hint", *([] if arguments.route_hint is True else [str(arguments.route_hint)])] if arguments.route_hint else []),
        *(["--ego-noise"] if arguments.ego_noise else []),
        f"--config-dir={config}",
        f"--table-cache={tables}",
        *(
            []
            if arguments.online
            else [
                f"--patch-cache={arguments.cache / 'patches'}",
                f"--augmented-copies={arguments.augmented_copies}",
            ]
        ),
        *preset,
        *(
            [
                (
                    "+datamodule.train.dataset.samples.pipeline.functions.2.func"
                    f".standing_start={arguments.standing_start}"
                )
            ]
            if arguments.standing_start
            else []
        ),
        *([f"+init_weights={arguments.init.resolve()}"] if arguments.init else []),
        *(["+init_new=[relative_route_hint_m]"] if arguments.init and arguments.route_hint else []),
        f"+wandb.name={arguments.name}",
        "+wandb.group=ml1023-fast",
        *arguments.overrides,
    ])
    # the callback saves every few thousand steps only
    trainer.save_checkpoint(output / "checkpoints/last.ckpt")
    timer = next(c for c in trainer.callbacks if isinstance(c, Timer))
    meta |= {
        "cameras": audit["cameras"],
        "truck_look": audit["truck_look"],
        "mast": audit["mast"],
        "wandb": json.loads((output / "run.json").read_text())["url"],
        "steps": trainer.global_step,
        "passes": round(trainer.global_step / trainer.num_training_batches, 2),
        "validation": {
            name: value.item()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("val/")
        },
        "timing": {
            "prepare_s": round(prepared - started, 1),
            "train_s": round(time.monotonic() - prepared, 1),
            "fit_s": round(timer.time_elapsed("train"), 1),
            "last_validation_s": round(timer.time_elapsed("validate"), 1),
            "total_s": round(time.monotonic() - started, 1),
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        },
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    sys.stdout.write(json.dumps(meta["timing"]) + "\n")


if __name__ == "__main__":
    main()
