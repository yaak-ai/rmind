import os
from pathlib import Path
from subprocess import check_output  # ruff: ignore[suspicious-subprocess-import]

import hydra
import pytorch_lightning as pl
import torch
import wandb
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.utilities import rank_zero_only
from structlog import get_logger

from rmind.utils.precision import auto_precision

logger = get_logger(__name__)


def _train(cfg: DictConfig) -> pl.Trainer:
    pl.seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision(cfg.matmul_precision)

    logger.debug("instantiating model", target=cfg.model._target_)
    model: pl.LightningModule = instantiate(cfg.model)
    if weights := cfg.get("init_weights"):  # a fine-tune: the weights only, a fresh optimizer and schedule
        state = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state)
    if path := cfg.get("compile_layers"):
        for layer in model.get_submodule(path):
            layer.compile()  # in place: parameter names and checkpoints stay the same

    logger.debug("instantiating datamodule", target=cfg.datamodule._target_)
    datamodule: pl.LightningDataModule = instantiate(cfg.datamodule)

    cfg.trainer.precision = auto_precision(cfg.trainer.precision)
    logger.debug("instantiating trainer", target=cfg.trainer._target_)
    trainer: pl.Trainer = instantiate(cfg.trainer)

    logger.debug("starting training")

    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))
    return trainer


@hydra.main(version_base=None)
def main(cfg: DictConfig) -> None:
    if (
        run := rank_zero_only(wandb.init)(
            config=OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),  # ty:ignore[invalid-argument-type]
            **cfg.wandb,
        )
    ) is not None and not os.environ.get("WANDB_GIT_COMMIT"):
        # inside docker there is no .git; the run is tied to a commit via WANDB_GIT_COMMIT
        paths = {
            Path(path).resolve()
            for path in check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard"],  # ruff: ignore[start-process-with-partial-path]
                universal_newlines=True,
            ).splitlines()
        }

        _ = run.log_code(
            root=".", include_fn=lambda path: Path(path).resolve() in paths
        )

    _train(cfg)


if __name__ == "__main__":
    import multiprocessing as mp

    mp.set_forkserver_preload(["rbyte", "polars"])

    main()
