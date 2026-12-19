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
        if new := cfg.get("init_new"):  # parameters of new inputs (names containing these) start fresh, all others must load
            own = model.state_dict()
            slots = "encoder.intra_position_embedding.weight"   # a new observation token sits after the old ones, before the patches
            if slots in state and state[slots].shape[0] == own[slots].shape[0] - 1:
                at = cfg.num_observations
                state[slots] = torch.cat([state[slots][:at], own[slots][at : at + 1], state[slots][at:]])
            fresh = [k for k in own if k not in state or state[k].shape != own[k].shape]
            if bad := [k for k in fresh if not any(n in k for n in new)] + [k for k in state if k not in own]:
                msg = f"init_weights: parameters neither loaded nor new: {bad}"
                raise ValueError(msg)
            state = {k: v for k, v in state.items() if k not in fresh}
            logger.info("init_weights: fresh parameters", keys=fresh)
        model.load_state_dict(state, strict=not new)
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
