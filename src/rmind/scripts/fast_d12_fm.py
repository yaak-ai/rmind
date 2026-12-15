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
from rmind.scripts.d12_fm_config import PRESETS

SOURCE = Path(__file__).resolve().parents[3]
MODELS = Path("/nasa/team-space/nikita/ml1023/fast/models")


def render_config(values: Path, output: Path) -> None:
    """The repository's configuration with the dataset templates rendered for `values`."""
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
        "--goal-encoding",
        choices=("none", "pose", "axis"),
        default="axis",
        help="goal headings: left out, as they are, or as `PalletAxis` features (default)",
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
        "goal_encoding": arguments.goal_encoding,
        "action_horizon": horizon,
    }

    render_config(dataset / "jobs.yaml", output / "config")
    prepare_d12_fm.main([
        f"--output={output}",
        f"--horizon={horizon}",
        "--datamodule=palletjack/d12_fm_sim",
        f"--data-root={dataset / 'jobs'}",
        f"--config-dir={config}",
        f"--table-cache={tables}",
    ])
    prepared = time.monotonic()
    trainer = train_d12_fm.main([
        f"--run-dir={output}",
        *(
            []
            if arguments.goal_encoding == "none"
            else ["--goal-heading", f"--goal-encoding={arguments.goal_encoding}"]
        ),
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
        f"+wandb.name={arguments.name}",
        "+wandb.group=ml1023-fast",
        *arguments.overrides,
    ])
    timer = next(c for c in trainer.callbacks if isinstance(c, Timer))
    audit = json.loads((output / "audit.json").read_text())
    meta |= {
        "truck_look": audit["truck_look"],
        "wandb": json.loads((output / "run.json").read_text())["url"],
        "steps": trainer.global_step,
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
