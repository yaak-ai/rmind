"""Launch the audited D12 FM experiment, or validate it with real-data training."""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, cast

import pytorch_lightning as pl
import torch
import wandb
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from rmind.data.d12_patches import cache_patches
from rmind.models.patch_policy_continuous import PatchPolicyContinuous
from rmind.scripts.d12_fm_config import (
    CAMERA_LAYOUTS,
    FORK_ENTRY,
    RTC_FM_HEAD,
    RTC_FM_INFERENCE_STEPS,
    configure_cameras,
    configure_ego_noise,
    configure_goal_heading,
    configure_route_hint,
    configure_wheel_angle,
    dataset_overrides,
)
from rmind.scripts.train import _train


def main(argv: list[str] | None = None) -> pl.Trainer | None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--camera-count", type=int, choices=(1, 3), default=3)
    parser.add_argument("--camera-layout", choices=CAMERA_LAYOUTS)
    parser.add_argument(
        "--sampling", choices=("uniform", "balanced"), default="uniform"
    )
    parser.add_argument("--steering-weight", type=float, default=1.0)
    parser.add_argument(
        "--fm-head",
        choices=("mlp", "rtc"),
        default="mlp",
        help="flow head: mlp (the config's) or rtc (the native token-time RTC head, "
        "trained from scratch with the rest of the model; export gets the RTC contract)",
    )
    parser.add_argument(
        "--goal-heading",
        action="store_true",
        help="goal tokens from the poses of the pallet's centre and its goal (`GoalAxis`)",
    )
    parser.add_argument(
        "--fork-entry",
        nargs="?",
        const="always",
        choices=FORK_ENTRY,
        help="with --goal-heading: the pallet's token also tells which end the forks enter, "
        "always (the default) or until the first lift above 300 mm",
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
        help="with --goal-heading: the route's next reversal and the current leg's direction (`rmind.data.d12.ROUTE_HINT`)",
    )
    parser.add_argument(
        "--ego-noise",
        action="store_true",
        help="with --goal-heading: train on wrong truck poses (`rmind.data.d12_ego_noise`)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        help="rendered Hydra configuration (default: the repository's)",
    )
    parser.add_argument(
        "--table-cache", type=Path, help="reuse the jobs' row tables from here"
    )
    parser.add_argument(
        "--patch-cache",
        type=Path,
        help="train on the frozen encoder's cached patches (encoded here if missing)",
    )
    parser.add_argument(
        "--augmented-copies",
        type=int,
        default=0,
        help="with --patch-cache: fixed augmented variants beside the clean one",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="extra Hydra overrides, e.g. trainer.max_epochs=40 (after the audited ones)",
    )
    arguments = parser.parse_args(argv)
    if (
        arguments.fork_entry or arguments.route_hint or arguments.ego_noise
    ) and not arguments.goal_heading:
        parser.error("--fork-entry, --route-hint and --ego-noise need --goal-heading")
    directory = arguments.run_dir.resolve()
    source = Path(__file__).resolve().parents[3]
    statistics = OmegaConf.load(directory / "action_stats.yaml")
    audit = json.loads((directory / "audit.json").read_text())
    audited = audit.get("camera_layout", "forward")
    layout = arguments.camera_layout or (
        "fork" if arguments.camera_count == 1 else audited
    )
    if layout != audited and {layout, audited} - {"forward", "fork"}:
        msg = f"{layout} cameras require a matching data audit, not {audited}"
        raise ValueError(msg)
    config_dir = (arguments.config_dir or source / "config").resolve()
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=palletjack/patch_policy/d12_fm",
                f"action_horizon={audit['action_horizon']}",
                f"action_mean={list(statistics.action_mean)}",
                f"action_std={list(statistics.action_std)}",
                *dataset_overrides(layout),
                *(
                    [f"datamodule={audit['datamodule']}"]
                    if "datamodule" in audit
                    else []
                ),
                *arguments.overrides,
            ],
        )
    configure_cameras(config, layout)
    if arguments.goal_heading:
        configure_goal_heading(config, fork_entry=arguments.fork_entry)
    if arguments.wheel_angle:
        configure_wheel_angle(config)
    if arguments.route_hint:
        configure_route_hint(config, arguments.route_hint)
    if arguments.ego_noise:
        configure_ego_noise(config)
    if "data_root" in audit:
        config.paths.d12 = audit["data_root"]
    if arguments.table_cache:
        OmegaConf.update(
            config, "table_cache", str(arguments.table_cache.resolve()), force_add=True
        )
    if arguments.steering_weight <= 0:
        msg = "steering weight must be positive"
        raise ValueError(msg)
    OmegaConf.update(
        config,
        "model.fm_action_weights",
        [1.0, arguments.steering_weight, 1.0],
        force_add=True,
    )
    if arguments.sampling == "balanced":
        config.datamodule.train._target_ = "rmind.data.d12_sampling.balanced_loader"
        OmegaConf.update(config, "datamodule.train.seed", config.seed, force_add=True)
        OmegaConf.update(
            config, "datamodule.train.balanced_fraction", 0.5, force_add=True
        )
    if arguments.fm_head == "rtc":
        config.model.fm_head = dict(RTC_FM_HEAD)
        config.model.fm_inference_steps = RTC_FM_INFERENCE_STEPS
    config.wandb.tags += [
        f"sampling:{arguments.sampling}",
        f"steering_weight:{arguments.steering_weight}",
        f"fm_head:{arguments.fm_head}",
    ]
    OmegaConf.update(config, "trainer.default_root_dir", str(directory), force_add=True)
    OmegaConf.update(config, "trainer.logger.save_dir", str(directory), force_add=True)
    OmegaConf.update(
        config,
        "trainer.callbacks.1.dirpath",
        str(directory / "checkpoints"),
        force_add=True,
    )
    config.trainer.callbacks.append({"_target_": "pytorch_lightning.callbacks.Timer"})
    config.paths.rbyte.cache = str(directory / "rbyte_cache")
    if arguments.resume:
        config.ckpt_path = str(arguments.resume.resolve())
    if arguments.smoke:
        if "datamodule" in audit:  # another dataset (e.g. simulated): its first jobs
            inputs = config.datamodule.train.dataset.samples.inputs
            inputs.job_dir = list(inputs.job_dir)[:2]
            val_inputs = config.datamodule.val.dataset.samples.inputs
            val_inputs.job_dir = list(val_inputs.job_dir)[:1]
        else:
            config.datamodule.train.dataset.samples.inputs.job_dir = [
                str(Path(config.paths.d12) / "2026-10-02--15-01-01"),
                str(Path(config.paths.d12) / "2026-10-12--15-40-43"),
            ]
            config.datamodule.val.dataset.samples.inputs.job_dir = [
                str(Path(config.paths.d12) / "2026-10-12--15-59-15")
            ]
        pl.seed_everything(config.seed, workers=True)
        torch.set_float32_matmul_precision(config.matmul_precision)
        model = instantiate(config.model)
        data = instantiate(config.datamodule)
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision="bf16-mixed",
            max_steps=3,
            limit_train_batches=12,
            limit_val_batches=2,
            num_sanity_val_steps=1,
            accumulate_grad_batches=4,
            gradient_clip_val=1.0,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, datamodule=data)
        checkpoint = directory / "smoke.ckpt"
        trainer.save_checkpoint(checkpoint)
        restored = PatchPolicyContinuous.load_from_checkpoint(checkpoint).cuda().eval()
        model.cuda().eval()
        batch = next(iter(data.val_dataloader()))
        batch = model.transfer_batch_to_device(batch, torch.device("cuda"), 0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(11)
            expected = model.eval()(batch)
            torch.manual_seed(11)
            actual = restored(batch)
        for key, value in expected.items(include_nested=True, leaves_only=True):
            torch.testing.assert_close(value, actual[key])
        sys.stdout.write(
            json.dumps({
                "smoke": "passed",
                "steps": trainer.global_step,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
            })
            + "\n"
        )
        return None
    if arguments.patch_cache:
        started = time.monotonic()
        encoded = cache_patches(
            config,
            arguments.patch_cache.resolve(),
            augmented=arguments.augmented_copies,
        )
        sys.stdout.write(
            json.dumps({
                "encoded_images": encoded,
                "patch_cache_s": round(time.monotonic() - started, 1),
            })
            + "\n"
        )
    OmegaConf.save(config, directory / "resolved.yaml", resolve=True)
    git = shutil.which("git")
    if git is None:
        msg = "git executable not found"
        raise RuntimeError(msg)
    paths = subprocess.check_output(
        [git, "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=source,
        text=True,
    ).splitlines()
    with tarfile.open(directory / "source.tar.gz", "w:gz") as archive:
        for path in paths:
            if (source / path).is_file():
                archive.add(source / path, arcname=path)
    resolved = cast("dict[str, Any]", OmegaConf.to_container(config, resolve=True))
    run = wandb.init(config=resolved, **config.wandb)
    # an offline run stages the files on its host, where a later sync cannot find them
    if not run.offline:
        run.log_code(
            root=str(source),
            include_fn=lambda path: str(Path(path).relative_to(source)) in paths,
        )
    (directory / "run.json").write_text(
        json.dumps({"id": run.id, "url": run.url}, indent=2) + "\n"
    )
    trainer = _train(config)
    run.finish()
    return trainer


if __name__ == "__main__":
    main()
