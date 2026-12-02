"""The lens bundle of a trained model: its preprocessing travels with every copy of it.

    checkpoint  ckpt["lens"] = lens.yaml text            LensBundleCallback
    W&B         model artifact: model.ckpt + lens.yaml + README.md,
                metadata lens.contract_sha256           LensWandbLogger (or write_bundle_dir)
    ONNX        metadata_props lens.yaml + model.onnx.lens.yaml + lens.yaml + README.md
                                                        embed_onnx (export scripts)
    TensorRT    <engine>.lens.yaml binding engine + ONNX sha256
                                                        `python -m lens bundle bind` after trtexec

The sidecar format, its checks and the README come from `lens.bundle` (yaak-ai/lens docs/bundle.md).
This module only decides *what* rmind records: the spec of `preprocess.spec` and a provenance block
built from the run's own config (W&B run path, source commits, the frame cache's data sheet). Nothing
here hard-codes a path or a host.
"""

import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import WandbLogger
from structlog import get_logger

from rmind.preprocess import contract_sha256, lens_package, plain_spec, preprocess_spec

__all__ = [
    "KEY",
    "LensBundleCallback",
    "LensBundleError",
    "LensWandbLogger",
    "check_checkpoint",
    "check_model_transform",
    "checkpoint_record",
    "config_spec",
    "embed_onnx",
    "provenance",
    "rmind_commit",
    "with_lens_bundle",
    "write_bundle_dir",
]

logger = get_logger(__name__)

RMIND_URL: Final = "https://github.com/yaak-ai/rmind"

KEY: Final = "lens"
"""Checkpoint key of the bundle (the sidecar YAML text, `lens.bundle.checkpoint_entry`)."""


class LensBundleError(RuntimeError):
    """A model artefact has no lens bundle, or it does not match the config."""


def rmind_commit() -> str | None:
    """rmind's commit: $WANDB_GIT_COMMIT / $RMIND_COMMIT (docker), else the checkout's HEAD."""
    for name in ("RMIND_COMMIT", "WANDB_GIT_COMMIT"):
        if os.environ.get(name):
            return os.environ[name]
    root = Path(__file__).resolve().parents[3]
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return None

    def run(*args: str) -> str:
        return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [git, "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()

    try:
        head = run("rev-parse", "HEAD")
        dirty = run("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("-dirty" if dirty else "")


def config_spec(config: Any) -> dict[str, Any] | None:
    """The run's lens spec: `preprocess.spec`, or the frozen lens template `preprocess.template`.
    None when the run has no `preprocess` (or it is null)."""
    if isinstance(config, Mapping) and not isinstance(config, DictConfig):
        config = OmegaConf.create(dict(config))
    node = OmegaConf.select(config, "preprocess")
    return None if node is None else preprocess_spec(node)


def _container(node: Any) -> dict[str, Any]:
    """A config node / mapping as a plain dict (anything else: empty)."""
    if isinstance(node, DictConfig):
        node = OmegaConf.to_container(node, resolve=True)
    if not isinstance(node, Mapping):
        return {}
    return {str(k): v for k, v in node.items()}


def provenance(
    preprocess: Any = None, extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Where the model came from (never checked; shown in the README): the frame cache's data sheet
    and split point from the `preprocess` node, the caller's `extra` (e.g. the frames' contracts),
    and the source commits of rmind and lens."""
    prov: dict[str, Any] = {"trainer": "rmind"}
    node = _container(preprocess)
    cache = _container(node.get("cache"))
    if cache.get("datasheet") is not None:
        prov["cache"] = str(cache["datasheet"])
    if cache.get("at") is not None:
        prov["cache_split_at"] = cache["at"]
    prov.update({k: v for k, v in _container(extra).items() if v is not None})
    prov["sources"] = {
        "rmind": f"{RMIND_URL} at {rmind_commit()}",
        "lens": lens_package().bundle.lens_commit(),
    }
    return prov


def run_path(run: Any) -> str | None:
    """`wandb:<entity>/<project>/<run id>` of a W&B run (None for none / disabled runs)."""
    if run is None or not getattr(run, "id", None) or getattr(run, "disabled", False):
        return None
    parts = (getattr(run, "entity", None), getattr(run, "project", None), run.id)
    return "wandb:" + "/".join(str(x) for x in parts if x)


def checkpoint_record(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The bundle record of a checkpoint dict.

    Raises:
        LensBundleError: If the checkpoint has no bundle (trained before bundles, or without
            `preprocess`).
    """
    entry = checkpoint.get(KEY)
    if not isinstance(entry, str):
        message = (
            "checkpoint has no lens bundle (ckpt['lens'] with the lens.yaml text): it was trained "
            "before bundles or without a preprocess spec; its preprocessing is unknown"
        )
        raise LensBundleError(message)
    return lens_package().bundle.read(entry)


def check_checkpoint(checkpoint: Mapping[str, Any], spec: Any) -> dict[str, Any]:
    """The checkpoint's bundle record, after checking it (lens.bundle.verify) and that it was
    trained on `spec` (the config's).

    Raises:
        LensBundleError: If the bundle is missing, broken or for another spec.
    """
    lens = lens_package()
    record = checkpoint_record(checkpoint)
    try:
        lens.bundle.verify(checkpoint[KEY], spec=lens.validate(plain_spec(spec)))
    except lens.bundle.BundleError as error:
        message = f"checkpoint lens bundle does not match the config: {error}"
        raise LensBundleError(message) from None
    return record


def check_model_transform(model: torch.nn.Module, preprocess: Any) -> None:
    """The image transform the model runs must be the config's `preprocess` spec.

    A fine-tuned model takes its transform from the pretrained checkpoint's hyperparameters, not
    from this run's config, so the bundle this run writes would describe the wrong preprocessing
    if they differed. Called at startup by `rmind.scripts.train` for runs with `preprocess`.

    Raises:
        LensBundleError: If the model has no `LensTail` (e.g. a model pretrained with the old
            torchvision transform) or one for another spec or split point.
    """
    from rmind.preprocess.transform import (  # ruff: ignore[import-outside-top-level]
        LensTail,
    )

    spec = preprocess_spec(preprocess)
    want = contract_sha256(spec)
    tails = [m for m in model.modules() if isinstance(m, LensTail)]
    if not tails:
        message = (
            "the run has `preprocess` but the model runs no LensTail: its image transform is not "
            "the lens spec (a model pretrained before `preprocess`?), so a lens bundle would "
            "describe the wrong preprocessing. Pretrain with a `*_lens` experiment first"
        )
        raise LensBundleError(message)
    node = _container(preprocess)
    at = _container(node.get("cache")).get("at")
    for tail in tails:
        if tail.contract_sha256 != want:
            message = (
                f"the model's LensTail runs contract {tail.contract_sha256[:16]}, the config's "
                f"preprocess is {want[:16]}: fine-tune with the preprocess the model was "
                "pretrained with (python -m lens diff tells what differs)"
            )
            raise LensBundleError(message)
        if at is not None and tail.split.at != lens_package().split(spec, at).at:
            message = (
                f"the model's LensTail starts after {tail.split.at} ops, the config's "
                f"preprocess.cache.at is {at}"
            )
            raise LensBundleError(message)


_provenance = provenance


class LensBundleCallback(pl.Callback):
    """Write the lens bundle into every checkpoint; refuse to resume from one trained on another
    preprocessing.

    `preprocess` is the run's `preprocess` node (`spec` or `template`, plus `cache`); `provenance`
    (optional) adds config-derived facts, e.g. the frames' contracts. The W&B run path is added
    once the logger has started.
    """

    def __init__(
        self, preprocess: Any, provenance: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__()
        self.spec = preprocess_spec(preprocess)
        self.contract_sha256 = contract_sha256(self.spec)
        self.provenance = _provenance(preprocess, provenance)
        self._entry: str | None = None

    def entry(self, trainer: pl.Trainer | None = None) -> str:
        if self._entry is None or trainer is not None:
            prov = dict(self.provenance)
            if (path := run_path(_wandb_run(trainer))) is not None:
                prov["training_run"] = path
            self._entry = lens_package().bundle.checkpoint_entry(self.spec, prov)
        return self._entry

    def setup(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,  # ruff: ignore[unused-method-argument]
        stage: str,  # ruff: ignore[unused-method-argument]
    ) -> None:
        self.entry(trainer)

    def on_save_checkpoint(
        self,
        trainer: pl.Trainer,  # ruff: ignore[unused-method-argument]
        pl_module: pl.LightningModule,  # ruff: ignore[unused-method-argument]
        checkpoint: dict[str, Any],
    ) -> None:
        checkpoint[KEY] = self.entry()

    def on_load_checkpoint(
        self,
        trainer: pl.Trainer,  # ruff: ignore[unused-method-argument]
        pl_module: pl.LightningModule,  # ruff: ignore[unused-method-argument]
        checkpoint: dict[str, Any],
    ) -> None:
        if not isinstance(checkpoint.get(KEY), str):
            # resuming from a checkpoint made before bundles: the model's own transform is checked
            # at startup (check_model_transform); say that this checkpoint could not be
            logger.warning(
                "resuming from a checkpoint without a lens bundle; its preprocessing is unchecked",
                contract=self.contract_sha256[:16],
            )
            return
        check_checkpoint(checkpoint, self.spec)


def _wandb_run(trainer: pl.Trainer | None) -> Any:
    if trainer is None:
        return None
    for lg in trainer.loggers:
        if isinstance(lg, WandbLogger):
            try:
                return lg.experiment
            except Exception:  # ruff: ignore[blind-except]  # disabled / not started
                return None
    return None


def write_bundle_dir(
    directory: Path,
    record: Mapping[str, Any],
    artifacts: list[str],
    title: str,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write `lens.yaml` + `README.md` for `artifacts` into `directory` (an artefact directory).

    `record` is the model's bundle record (from its checkpoint); `extra` is added to its
    provenance (e.g. the export step). Returns the lens.yaml path.
    """
    lens = lens_package()
    rec = dict(record)
    rec.pop("binds", None)
    if extra:
        rec["provenance"] = {**(rec.get("provenance") or {}), **dict(extra)}
    directory.mkdir(parents=True, exist_ok=True)
    sidecar = directory / lens.bundle.SIDECAR
    sidecar.write_text(lens.bundle.dumps(rec))
    (directory / "README.md").write_text(lens.bundle.readme(rec, artifacts, title))
    lens.bundle.verify(sidecar)
    return sidecar


def embed_onnx(onnx_path: Path, record: Mapping[str, Any]) -> Path:
    """Put the bundle into an ONNX file's metadata and write `<file>.onnx.lens.yaml` beside it.

    Loads the graph without its external data and saves it back in place, so an external weights
    file (`model.onnx.data`) is left untouched. Returns the sidecar path.
    """
    import onnx  # ruff: ignore[import-outside-top-level]

    lens = lens_package()
    rec = dict(record)
    rec.pop("binds", None)
    model = onnx.load(str(onnx_path), load_external_data=False)
    lens.bundle.embed_onnx(model, rec)
    onnx.save(model, str(onnx_path))
    sidecar = onnx_path.with_name(onnx_path.name + ".lens.yaml")
    sidecar.write_text(lens.bundle.dumps(rec))
    lens.bundle.verify(onnx_path)
    return sidecar


WANDB_LOGGER: Final = "pytorch_lightning.loggers.WandbLogger"
BUNDLE_CALLBACK: Final = "rmind.preprocess.bundle.LensBundleCallback"


def with_lens_bundle(config: DictConfig) -> DictConfig:
    """Make a run with `preprocess` carry its bundle: add `LensBundleCallback` to the trainer's
    callbacks (unless the config has one) and log W&B model artifacts with `LensWandbLogger`.
    Runs without `preprocess` are left unchanged. Idempotent."""
    if OmegaConf.select(config, "preprocess") is None:
        return config
    callbacks = OmegaConf.select(config, "trainer.callbacks")
    if callbacks is None:
        OmegaConf.update(config, "trainer.callbacks", [], force_add=True)
        callbacks = config.trainer.callbacks
    if not any(OmegaConf.select(c, "_target_") == BUNDLE_CALLBACK for c in callbacks):
        callbacks.append({"_target_": BUNDLE_CALLBACK, "preprocess": "${preprocess}"})
    if OmegaConf.select(config, "trainer.logger._target_") == WANDB_LOGGER:
        config.trainer.logger._target_ = f"{__name__}.LensWandbLogger"
    return config


class LensWandbLogger(WandbLogger):
    """WandbLogger whose model artifacts carry the bundle: model.ckpt + lens.yaml + README.md, and
    the contract in the artifact metadata (`lens.contract_sha256`, `lens.semantics`).

    A checkpoint without a bundle is refused (raise), so a model never reaches W&B without its
    preprocessing. Use it with `LensBundleCallback`.
    """

    def _scan_and_log_checkpoints(self, checkpoint_callback: Any) -> None:
        import wandb  # ruff: ignore[import-outside-top-level]
        from pytorch_lightning.loggers.utilities import (  # ruff: ignore[import-outside-top-level]
            _scan_checkpoints,  # ruff: ignore[import-private-name]  # as WandbLogger does
        )

        for t, p, s, _ in _scan_checkpoints(
            checkpoint_callback, self._logged_model_time
        ):
            record = checkpoint_record(
                torch.load(p, map_location="cpu", weights_only=False, mmap=True)
            )
            metadata = {
                "score": s.item() if isinstance(s, torch.Tensor) else s,
                "original_filename": Path(p).name,
                checkpoint_callback.__class__.__name__: {
                    k: getattr(checkpoint_callback, k)
                    for k in (
                        "monitor",
                        "mode",
                        "save_last",
                        "save_top_k",
                        "save_weights_only",
                        "_every_n_train_steps",
                    )
                    if hasattr(checkpoint_callback, k)
                },
                "lens": {
                    "contract_sha256": record["contract_sha256"],
                    "semantics": record["semantics"],
                    "backend": record.get("backend", "lens"),
                },
            }
            if not self._checkpoint_name:
                self._checkpoint_name = f"model-{self.experiment.id}"
            artifact = wandb.Artifact(
                name=self._checkpoint_name, type="model", metadata=metadata
            )
            artifact.add_file(p, name="model.ckpt", policy=self.add_file_policy)
            with tempfile.TemporaryDirectory() as tmp:
                sidecar = write_bundle_dir(
                    Path(tmp),
                    record,
                    ["model.ckpt"],
                    f"rmind model {self._checkpoint_name}",
                )
                artifact.add_file(str(sidecar), name=sidecar.name)
                artifact.add_file(str(Path(tmp) / "README.md"), name="README.md")
                aliases = (
                    ["latest", "best"]
                    if p == checkpoint_callback.best_model_path
                    else ["latest"]
                )
                self.experiment.log_artifact(artifact, aliases=aliases)
            self._logged_model_time[p] = t
