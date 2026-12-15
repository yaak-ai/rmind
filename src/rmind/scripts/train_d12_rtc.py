"""Launch the experimental native D12 RTC head from an audited flow-matching baseline.

The baseline may use any camera layout in `CAMERA_LAYOUTS` (fork-only, or the fork plus the
forward or backward side pair); the RTC run keeps its cameras.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import pytorch_lightning as pl
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from rmind.models.patch_policy_continuous import PatchPolicyContinuous
from rmind.scripts.d12_fm_config import (
    CAMERA_LAYOUTS,
    RTC_FM_HEAD,
    RTC_FM_INFERENCE_STEPS,
)

if TYPE_CHECKING:
    from rmind.components.rtc_flow_head import TokenTimeFlowHead

ACTION_HORIZON = 50
TRAIN_JOB_COUNT = 34
VALIDATION_JOB_COUNT = 4


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, document: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(document, indent=2) + "\n")


class SmokeCheckpointQuarantine(pl.Callback):
    @override
    def on_save_checkpoint(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        checkpoint["test_only"] = True
        checkpoint["rtc_test_fixture"] = {
            "deployable": False,
            "head_trained": False,
            "purpose": "three-step training smoke, not a deployment candidate",
        }


def camera_layout(config: DictConfig) -> str:
    cameras = tuple(config.model.cameras)
    for layout, layout_cameras in CAMERA_LAYOUTS.items():
        if cameras == layout_cameras:
            return layout
    msg = f"The baseline cameras {list(cameras)} are not a D12 camera layout"
    raise ValueError(msg)


def build_config(
    baseline: Path,
    directory: Path,
    *,
    any_split: bool = False,
    lr: float = 3e-5,
    max_steps: int | None = None,
    head: str = "rtc",
) -> DictConfig:
    """`head="mlp"` is the control arm: the same warm start and recipe, but a freshly
    initialized copy of the baseline's own (non-RTC) flow head instead of the RTC head."""
    if head not in {"rtc", "mlp"}:
        msg = f"head must be rtc or mlp, not {head}"
        raise ValueError(msg)
    config = cast("DictConfig", OmegaConf.load(baseline / "resolved.yaml"))
    layout = camera_layout(config)
    if config.model.action_horizon != ACTION_HORIZON:
        msg = "The baseline must be H50"
        raise ValueError(msg)
    if not any_split and (
        len(config.datamodule.train.dataset.samples.inputs.job_dir) != TRAIN_JOB_COUNT
        or len(config.datamodule.val.dataset.samples.inputs.job_dir)
        != VALIDATION_JOB_COUNT
    ):
        msg = "Expected the original34/4 whole-job split (--any-split for other data)"
        raise ValueError(msg)
    if max_steps is not None:
        config.trainer.max_steps = max_steps
        OmegaConf.update(
            config,
            "model.lr_scheduler.scheduler.num_training_steps",
            max_steps,
            force_add=True,
        )
    if head == "rtc":
        config.model.fm_head = dict(RTC_FM_HEAD)
        config.model.fm_inference_steps = RTC_FM_INFERENCE_STEPS
    OmegaConf.update(config, "rtc_head", head, force_add=True)
    config.model.optimizer.lr = lr
    config.matmul_precision = "highest"
    config.ckpt_path = None
    config.trainer.precision = "32-true"
    config.trainer.default_root_dir = str(directory)
    config.trainer.logger.save_dir = str(directory)
    config.trainer.callbacks[1].dirpath = str(directory / "checkpoints")
    config.paths.rbyte.cache = str(directory / "rbyte_cache")
    config.wandb.name = (
        f"d12-rtc-native-{layout}-h50-fp32"
        if head == "rtc"
        else f"d12-ctrl-mlp-head-{layout}-h50-fp32"
    )
    config.wandb.tags += [
        tag
        for tag in (
            "training_time_rtc",
            "native_time_embedding",
            "fp32",
            "experimental_not_deployed",
            f"camera_layout:{layout}",
        )
        if tag not in config.wandb.tags
    ]
    config.wandb.notes = (
        f"Experimental native token-time RTC: {layout} cameras "
        f"{list(config.model.cameras)}, "
        + (
            "the baseline's own job split, "
            if any_split
            else "original34train/4val jobs, "
        )
        +
        "30Hz H50 actions,6-frame history at5Hz, height+missing mask, no subgoals. "
        f"Compatible vision/trunk/state weights from baseline {baseline.name}; "
        "fresh RTC head. "
        "Native analytical time encoding, no external vector/JAX runtime. "
        "Prefix0..6 sampled proportional exp(-length);5 Euler steps. "
        "FP32/noTF32, frozenDINO, originalAdamW betas/decay and warmup/cosine over "
        f"{config.trainer.max_steps} steps, lr{lr:g}. "
        "D12 experimental authorization, not proxy-quality or deployment certification."
    )
    # smoke picks real-truck recordings by name unless the run keeps its own split
    OmegaConf.update(config, "rtc_own_split", any_split, force_add=True)
    return config


def warmstart(model: Any, source_state: dict) -> dict:
    destination = model.state_dict()
    shared = {
        name: value
        for name, value in source_state.items()
        if not name.startswith("fm_head.")
    }
    expected = {name for name in destination if not name.startswith("fm_head.")}
    if set(shared) != expected:
        msg = f"Non-head state mismatch: missing={sorted(expected - set(shared))}, extra={sorted(set(shared) - expected)}"
        raise ValueError(msg)
    for name, value in shared.items():
        if value.shape != destination[name].shape:
            msg = f"Warmstart tensor shape mismatch: {name}"
            raise ValueError(msg)
    for name in ("action_mean", "action_std"):
        if not torch.equal(shared[name], destination[name]):
            msg = f"Action normalization changed: {name}"
            raise ValueError(msg)
    fresh_head = {
        name: value.clone()
        for name, value in destination.items()
        if name.startswith("fm_head.")
    }
    result = model.load_state_dict(shared, strict=False)
    if set(result.missing_keys) != set(fresh_head) or result.unexpected_keys:
        msg = "Unexpected partial-load result"
        raise ValueError(msg)
    loaded = model.state_dict()
    if any(not torch.equal(loaded[name], value) for name, value in shared.items()):
        msg = "A shared tensor did not load exactly"
        raise ValueError(msg)
    if any(not torch.equal(loaded[name], value) for name, value in fresh_head.items()):
        msg = "The new RTC head was modified by warmstart"
        raise ValueError(msg)
    return {
        "loaded_nonhead_tensors": len(shared),
        "loaded_nonhead_elements": sum(value.numel() for value in shared.values()),
        "ignored_source_head_keys": sorted(
            name for name in source_state if name.startswith("fm_head.")
        ),
        "fresh_destination_head_keys": sorted(fresh_head),
        "all_shared_tensors_bitwise_equal": True,
        "new_head_unchanged": True,
        "action_normalization_bitwise_equal": True,
        "native_time_mode": getattr(model.fm_head, "time_embedding_mode", None),
        "native_time_frequency_sha256": hashlib.sha256(
            model.fm_head.time_frequency.cpu().numpy().tobytes()
        ).hexdigest()
        if hasattr(model.fm_head, "time_frequency")
        else None,
    }


class TrainingHealth(pl.Callback):
    def __init__(
        self, directory: Path, early_steps: tuple[int, ...] = (1, 100)
    ) -> None:
        super().__init__()
        self.directory = directory
        self.early_steps = set(early_steps)
        self.saved = set()

    @override
    def on_before_optimizer_step(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        model = pl_module
        norms = {}
        for group, prefix in (("head", "fm_head."), ("trunk", "encoder.")):
            gradients = [
                parameter.grad.detach()
                for name, parameter in model.named_parameters()
                if name.startswith(prefix) and parameter.grad is not None
            ]
            if not gradients or any(
                not torch.isfinite(value).all() for value in gradients
            ):
                msg = f"Missing or nonfinite {group} gradients"
                raise FloatingPointError(msg)
            norm = float(
                torch.sqrt(
                    cast(
                        "torch.Tensor",
                        sum(value.float().square().sum() for value in gradients),
                    )
                )
            )
            if not norm > 0:
                msg = f"Zero {group} gradient norm"
                raise FloatingPointError(msg)
            norms[group + "_grad_norm"] = norm
        row = {
            "utc": datetime.now(UTC).isoformat(),
            "optimizer_step": trainer.global_step + 1,
            **norms,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "gpu_allocated_gb": torch.cuda.memory_allocated() / 1e9,
        }
        with (self.directory / "health.jsonl").open("a", buffering=1) as stream:
            stream.write(json.dumps(row) + "\n")

    @override
    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if loss is None or not torch.isfinite(loss).all():
            msg = "Nonfinite training loss"
            raise FloatingPointError(msg)
        step = trainer.global_step
        if step in self.early_steps and step not in self.saved:
            directory = self.directory / "checkpoints"
            directory.mkdir(exist_ok=True)
            path = directory / f"early-step={step}.ckpt"
            trainer.save_checkpoint(path)
            self.saved.add(step)
            write_json(
                path.with_suffix(".json"),
                {
                    "step": step,
                    "utc": datetime.now(UTC).isoformat(),
                    "path": str(path),
                    "sha256": digest(path),
                    "loss": float(loss.detach()),
                    "experimental_not_deployed": True,
                },
            )


def resolved_executable(name: str) -> str:
    if name not in {"git", "nvidia-smi"}:
        msg = "Only the fixed git and nvidia-smi provenance commands are supported"
        raise ValueError(msg)
    executable = shutil.which(name)
    if executable is None:
        msg = f"Required provenance executable is missing: {name}"
        raise FileNotFoundError(msg)
    return str(Path(executable).resolve())


def archive_inputs(
    config: DictConfig, baseline: Path, directory: Path, checkpoint: Path
) -> None:
    root = Path(__file__).resolve().parents[3]
    git = resolved_executable("git")
    nvidia_smi = resolved_executable("nvidia-smi")
    paths = subprocess.check_output(
        [git, "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        text=True,
    ).splitlines()
    with tarfile.open(directory / "source.tar.gz", "w:gz") as archive:
        for name in sorted(set(paths)):
            if (root / name).is_file():
                archive.add(root / name, arcname=name)
    with tarfile.open(directory / "source.tar.gz", "r:gz") as archive:
        archive.extractall(directory / "source_snapshot", filter="data")
    records = set()
    for split in ("train", "val"):
        for job in config.datamodule[split].dataset.samples.inputs.job_dir:
            folder = Path(job)
            records |= {folder / "data_for_training.mcap", folder / "dropoff.parquet"}
            records.update(folder.glob("height--*.mcap"))
            records.update(folder.glob("cam_*/frame_info_*.txt"))
            records.update(folder.glob("cam_*/video.mp4"))
    if any(not path.is_file() for path in records):
        msg = "A required dataset input is missing"
        raise FileNotFoundError(msg)

    def record(path: Path) -> dict[str, Any]:
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        dataset = list(pool.map(record, sorted(records)))
    write_json(
        directory / "inputs.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "dataset": dataset,
            "dataset_scope": "All38 jobs: trainingMCAP, dropoff, height sidecars, camera frame indexes and MP4s; standarddata.mcap is not consumed",
            "checkpoint": record(checkpoint),
            "baseline": [
                record(baseline / name)
                for name in ("resolved.yaml", "action_stats.yaml", "audit.json")
            ],
            "source_archive": record(directory / "source.tar.gz"),
            "resolved_config": record(directory / "resolved.yaml"),
            "git_head": subprocess.check_output(
                [git, "rev-parse", "HEAD"], cwd=root, text=True
            ).strip(),
            "provenance_executables": {"git": git, "nvidia-smi": nvidia_smi},
            "git_status": subprocess.check_output(
                [git, "status", "--short"], cwd=root, text=True
            ),
            "gpu_inventory": subprocess.check_output(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,uuid,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
    )
    for name in ("action_stats.yaml", "audit.json"):
        shutil.copy2(baseline / name, directory / name)


def smoke(config: DictConfig, checkpoint: Path, directory: Path) -> None:
    smoke_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    train_inputs = smoke_config.datamodule.train.dataset.samples.inputs
    val_inputs = smoke_config.datamodule.val.dataset.samples.inputs
    if config.get("rtc_own_split", False):  # e.g. simulated jobs: their first ones
        train_inputs.job_dir = list(train_inputs.job_dir)[:2]
        val_inputs.job_dir = list(val_inputs.job_dir)[:1]
    else:
        train_inputs.job_dir = [
            str(Path(config.paths.d12) / name)
            for name in (
                "2026-08-25--16-35-31",
                "2026-10-02--15-01-01",
                "2026-10-12--15-40-43",
            )
        ]
        val_inputs.job_dir = [str(Path(config.paths.d12) / "2026-10-12--15-59-15")]
    pl.seed_everything(config.seed, workers=True)
    model = instantiate(smoke_config.model)
    audit = warmstart(
        model,
        torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"],
    )
    write_json(directory / "warmstart.json", audit)
    data = instantiate(smoke_config.datamodule)
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        precision="32-true",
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
        callbacks=[
            TrainingHealth(directory, early_steps=()),
            SmokeCheckpointQuarantine(),
        ],
    )
    trainer.fit(model, datamodule=data)
    path = directory / "smoke.ckpt"
    trainer.save_checkpoint(path)
    restored = (
        PatchPolicyContinuous
        .load_from_checkpoint(path, map_location="cpu")
        .cuda()
        .eval()
    )
    model.cuda().eval()
    features = torch.randn(2, 512, device="cuda")
    noise = torch.randn(2, 50, 3, device="cuda")
    prefix = torch.randn_like(noise)
    mask = torch.arange(50, device="cuda")[None] < torch.tensor(
        [[0], [6]], device="cuda"
    )
    rtc = hasattr(model.fm_head, "max_prefix")
    with torch.inference_mode():
        if rtc:
            expected = model.fm_head.sample(features, noise, prefix, mask)
            actual = cast("TokenTimeFlowHead", restored.fm_head).sample(
                features, noise, prefix, mask
            )
        else:  # control arm (plain flow head): the same reload check, no prefix
            flat = noise.reshape(2, -1)
            expected = model.fm_sample(features, x0=flat)
            actual = restored.fm_sample(features, x0=flat)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    write_json(
        directory / "passed.json",
        {
            "steps": trainer.global_step,
            "precision": "32-true",
            "head_and_trunk_gradients_checked": True,
            "checkpoint_sha256": digest(path),
            "explicit_noise_reload_max_error": float((actual - expected).abs().max()),
            "native_time_mode": getattr(restored.fm_head, "time_embedding_mode", None),
            "head": "rtc" if rtc else "mlp",
            "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "smoke", "train"), required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Baseline checkpoint (default: checkpoints/epoch=5-step=35000.ckpt under it)",
    )
    parser.add_argument(
        "--any-split",
        action="store_true",
        help="keep the baseline's own train/val jobs instead of requiring the original "
        "34/4 real-truck split (e.g. simulated jobs); smoke then uses their first jobs",
    )
    parser.add_argument("--lr", type=float, default=3e-5, help="prepare: learning rate")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="prepare: batch 8 x accumulate 1, no activation checkpointing, 8 loader threads "
        "(same effective batch; ~4x faster on a 4090)",
    )
    parser.add_argument(
        "--head",
        choices=("rtc", "mlp"),
        default="rtc",
        help="prepare: rtc (the RTC head) or mlp (control: a fresh copy of the "
        "baseline's own flow head, same warm start and recipe)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="prepare: training steps, also the cosine schedule length "
        "(default: the baseline's)",
    )
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    checkpoint = (
        args.checkpoint or args.baseline / "checkpoints/epoch=5-step=35000.ckpt"
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.phase == "prepare":
        directory.mkdir(parents=True, exist_ok=False)
        config = build_config(
            args.baseline,
            directory,
            any_split=args.any_split,
            lr=args.lr,
            max_steps=args.max_steps,
            head=args.head,
        )
        if args.fast:
            for key, value in (
                ("datamodule.train.batch_size", 8),
                ("trainer.accumulate_grad_batches", 1),
                ("model.encoder.checkpoint", False),
                ("datamodule.train.num_workers", 8),
            ):
                OmegaConf.update(config, key, value, force_add=True)
        OmegaConf.save(config, directory / "resolved.yaml", resolve=True)
        archive_inputs(config, args.baseline, directory, checkpoint)
        return
    config = cast("DictConfig", OmegaConf.load(directory / "resolved.yaml"))
    inputs = json.loads((directory / "inputs.json").read_text())
    if (
        digest(checkpoint) != inputs["checkpoint"]["sha256"]
        or digest(directory / "resolved.yaml") != inputs["resolved_config"]["sha256"]
    ):
        msg = "Frozen checkpoint/config changed"
        raise ValueError(msg)
    if args.phase == "smoke":
        smoke_directory = directory / "smoke"
        smoke_directory.mkdir(exist_ok=False)
        smoke(config, checkpoint, smoke_directory)
        return
    if (
        not (directory / "smoke/passed.json").is_file()
        or (directory / "run.json").exists()
    ):
        msg = "Requires successful smoke and no existing full run"
        raise ValueError(msg)
    pl.seed_everything(config.seed, workers=True)
    model = instantiate(config.model)
    audit = warmstart(
        model,
        torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"],
    )
    write_json(directory / "warmstart.json", audit)
    run = wandb.init(
        config=cast("dict[str, Any]", OmegaConf.to_container(config, resolve=True)),
        **config.wandb,
    )
    write_json(
        directory / "run.json",
        {
            "id": run.id,
            "url": run.url,
            "pid": os.getpid(),
            "started_utc": datetime.now(UTC).isoformat(),
            "experimental_not_deployed": True,
            "launcher": str(Path(__file__).resolve()),
            "launcher_sha256": digest(Path(__file__).resolve()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
            "precision": "32-true",
            "tf32": torch.backends.cuda.matmul.allow_tf32,
        },
    )
    data = instantiate(config.datamodule)
    trainer = instantiate(config.trainer)
    trainer.callbacks.append(TrainingHealth(directory))
    trainer.fit(model, datamodule=data)
    run.finish()


if __name__ == "__main__":
    main()
