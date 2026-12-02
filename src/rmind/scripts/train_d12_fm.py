"""Launch the audited D12 FM experiment, or validate it with real-data training."""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any, cast

import pytorch_lightning as pl
import torch
import wandb
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import ListConfig, OmegaConf

from rmind.data.d12_frames import FRAME_FORMATS, resolve_lens, unresolved
from rmind.models.patch_policy_continuous import PatchPolicyContinuous
from rmind.scripts.d12_fm_config import configure_cameras, dataset_overrides
from rmind.scripts.train import _train


def _resolve_frames_contract(config: Any, *, print_only: bool) -> None:
    """Fill null `d12_frames.lens` digests (kit_png_full until pinned) from lens or
    the cache's SPEC.json, so the dataloader, checkpoints and export see concrete
    contracts. Configs whose digests are all set are left untouched.

    Raises:
        ValueError: If a digest stays unresolved and this is not `--print-config`.
    """
    lens = OmegaConf.select(config, "d12_frames.lens")
    if lens is None or not unresolved(lens):
        return
    jobs = [
        Path(job)
        for split in ("train", "val")
        for job in config.datamodule[split].dataset.samples.inputs.job_dir
    ]
    resolved = resolve_lens(
        lens,
        (
            camera / "frames" / str(config.d12_frames.dir)
            for job in jobs
            if job.is_dir()
            for camera in sorted(job.iterdir())
            if camera.is_dir()
        ),
    )
    OmegaConf.update(config, "d12_frames.lens", resolved, merge=False)
    if unresolved(resolved) and not print_only:
        msg = (
            f"d12_frames={config.d12_frames.name}: no lens contract for "
            f"{unresolved(resolved)} (lens does not know the template and no SPEC.json "
            "in the frame caches names it)"
        )
        raise ValueError(msg)


WANDB_LOGGER = "pytorch_lightning.loggers.WandbLogger"


def _check_image_size(config: Any) -> None:
    """The model's input size and patch count must be the spec's (the D12 sizes are literals in
    the experiment config; the spec is a frozen lens template, so they cannot drift silently).

    Raises:
        ValueError: If `image_resize` / `num_patches` disagree with `preprocess`.
    """
    from rmind.preprocess import (  # ruff: ignore[import-outside-top-level]
        num_patches,
        out_hw,
        preprocess_spec,
    )

    spec = preprocess_spec(config.preprocess)
    patch = int(config.preprocess.patch_size)
    expected = {"image_resize": out_hw(spec), "num_patches": num_patches(spec, patch)}
    for key, want in expected.items():
        got = OmegaConf.select(config, key)
        got = list(got) if isinstance(got, ListConfig) else got
        if got is not None and got != want:
            msg = f"{key}={got} but preprocess outputs {want} (patch {patch})"
            raise ValueError(msg)


def _smoke_artifact(config: Any, checkpoint: Path, directory: Path) -> Path | None:
    """A local directory laid out like the run's W&B model artifact (None without
    `preprocess`: no bundle to carry)."""
    if OmegaConf.select(config, "preprocess") is None:
        return None
    from rmind.preprocess.bundle import (  # ruff: ignore[import-outside-top-level]
        checkpoint_record,
        write_bundle_dir,
    )

    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, directory / "model.ckpt")
    record = checkpoint_record(
        torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    )
    write_bundle_dir(directory, record, ["model.ckpt"], "rmind model (smoke)")
    return directory


def _add_lens_bundle(config: Any) -> None:
    """Runs with `preprocess` (lens frames) record the model's lens bundle (the spec it serves
    with: lens.yaml) in every checkpoint and W&B model artifact; the ONNX export and the engine
    sidecars carry it on."""
    if OmegaConf.select(config, "preprocess") is None:
        return
    _check_image_size(config)
    config.trainer.callbacks.append({
        "_target_": "rmind.preprocess.bundle.LensBundleCallback",
        "preprocess": "${preprocess}",
        "provenance": {
            "frames": "${d12_frames.name}",
            "frames_contract_sha256": "${d12_frames.lens.contract_sha256}",
        },
    })
    if OmegaConf.select(config, "trainer.logger._target_") == WANDB_LOGGER:
        config.trainer.logger._target_ = "rmind.preprocess.bundle.LensWandbLogger"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="write the resolved config to stdout and exit without training",
    )
    parser.add_argument(
        "--smoke-accelerator",
        choices=("gpu", "cpu"),
        default="gpu",
        help="--smoke on the CPU (3 fp32 steps; no GPU needed)",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--camera-count", type=int, choices=(1, 3), default=3)
    parser.add_argument("--camera-layout", choices=("forward", "backward", "fork"))
    parser.add_argument(
        "--sampling", choices=("uniform", "balanced"), default="uniform"
    )
    parser.add_argument("--steering-weight", type=float, default=1.0)
    parser.add_argument(
        "--frames",
        choices=tuple(FRAME_FORMATS),
        default="jpeg",
        help="legacy 256x144 JPEGs, truck-chain 256x144_kit PNGs, or the same "
        "chain with full-range colour (256x144_kit_full)",
    )
    arguments = parser.parse_args()
    directory = arguments.run_dir.resolve()
    source = Path(__file__).resolve().parents[3]
    statistics = OmegaConf.load(directory / "action_stats.yaml")
    audit = json.loads((directory / "audit.json").read_text())
    layout = arguments.camera_layout or (
        "fork" if arguments.camera_count == 1 else audit.get("camera_layout", "forward")
    )
    if (layout == "backward") != (audit.get("camera_layout") == "backward"):
        msg = "backward cameras require a matching data audit"
        raise ValueError(msg)
    with initialize_config_dir(config_dir=str(source / "config"), version_base=None):
        config = compose(
            config_name="train",
            overrides=[
                "experiment=palletjack/patch_policy/d12_fm",
                f"action_horizon={audit['action_horizon']}",
                f"action_mean={list(statistics.action_mean)}",
                f"action_std={list(statistics.action_std)}",
                *dataset_overrides(layout),
                f"d12_frames={arguments.frames}",
            ],
        )
    configure_cameras(config, layout)
    if "data_root" in audit:
        config.paths.d12 = audit["data_root"]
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
    _resolve_frames_contract(config, print_only=arguments.print_config)
    config.wandb.tags += [
        f"sampling:{arguments.sampling}",
        f"steering_weight:{arguments.steering_weight}",
        f"frames:{arguments.frames}",
    ]
    config.wandb.notes += f" Frames: d12_frames={arguments.frames}."
    OmegaConf.update(config, "trainer.default_root_dir", str(directory), force_add=True)
    OmegaConf.update(config, "trainer.logger.save_dir", str(directory), force_add=True)
    OmegaConf.update(
        config,
        "trainer.callbacks.1.dirpath",
        str(directory / "checkpoints"),
        force_add=True,
    )
    config.paths.rbyte.cache = str(directory / "rbyte_cache")
    # every checkpoint records the frames' lens contract (null for the JPEGs)
    config.trainer.callbacks.append({
        "_target_": "rmind.data.d12_frames.LensContractCallback",
        "lens": "${d12_frames.lens}",
    })
    _add_lens_bundle(config)
    if arguments.resume:
        config.ckpt_path = str(arguments.resume.resolve())
    if arguments.print_config:
        sys.stdout.write(OmegaConf.to_yaml(config, resolve=True))
        return
    if arguments.smoke:
        config.datamodule.train.dataset.samples.inputs.job_dir = [
            str(Path(config.paths.d12) / "2026-10-02--15-01-01"),
            str(Path(config.paths.d12) / "2026-10-12--15-40-43"),
        ]
        config.datamodule.val.dataset.samples.inputs.job_dir = [
            str(Path(config.paths.d12) / "2026-10-12--15-59-15")
        ]
        gpu = arguments.smoke_accelerator == "gpu"
        for split in () if gpu else ("train", "val"):  # no pinned memory without CUDA
            OmegaConf.update(config, f"datamodule.{split}.pin_memory", value=False)
        pl.seed_everything(config.seed, workers=True)
        torch.set_float32_matmul_precision(config.matmul_precision)
        model = instantiate(config.model)
        data = instantiate(config.datamodule)
        device = torch.device("cuda" if gpu else "cpu")
        # the lens callbacks of the run (frames contracts + bundle), so the smoke checkpoint
        # carries what a real one does
        lens_callbacks = [
            instantiate(callback)
            for callback in config.trainer.callbacks
            if str(callback.get("_target_", "")).startswith((
                "rmind.data.d12_frames.",
                "rmind.preprocess.",
            ))
        ]
        trainer = pl.Trainer(
            accelerator=arguments.smoke_accelerator,
            devices=1,
            precision="bf16-mixed" if gpu else "32-true",
            callbacks=lens_callbacks,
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
        # the run config export_d12_fm takes (--config)
        OmegaConf.save(config, directory / "smoke_resolved.yaml", resolve=True)
        # the W&B model artifact layout (LensWandbLogger): model.ckpt + lens.yaml + README.md
        bundle_dir = _smoke_artifact(config, checkpoint, directory / "smoke_artifact")
        restored = (
            PatchPolicyContinuous
            .load_from_checkpoint(checkpoint, map_location=device)
            .to(device)
            .eval()
        )
        model.to(device).eval()
        batch = next(iter(data.val_dataloader()))
        batch = model.transfer_batch_to_device(batch, device, 0)
        with (
            torch.no_grad(),
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu),
        ):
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
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.0,
                "checkpoint": str(checkpoint),
                "artifact": None if bundle_dir is None else str(bundle_dir),
            })
            + "\n"
        )
        return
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
    run.log_code(
        root=str(source),
        include_fn=lambda path: str(Path(path).relative_to(source)) in paths,
    )
    (directory / "run.json").write_text(
        json.dumps({"id": run.id, "url": run.url}, indent=2) + "\n"
    )
    _train(config)
    run.finish()


if __name__ == "__main__":
    main()
