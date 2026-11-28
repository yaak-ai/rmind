from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, override

import jq  # ty:ignore[unresolved-import]
import pytorch_lightning as pl
import torch
from deepdiff import DeepDiff
from lightning_fabric.utilities.types import _MAP_LOCATION_TYPE, _PATH
from lightning_utilities.core.rank_zero import rank_zero_warn
from omegaconf import OmegaConf
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    InstanceOf,
    validate_call,
)
from pytorch_lightning.core.saving import _load_state, pl_load  # noqa: PLC2701
from pytorch_lightning.utilities.migration.utils import (
    _pl_migrate_checkpoint,  # noqa: PLC2701
    pl_legacy_patch,
)
from pytorch_lightning.utilities.model_helpers import (
    _restricted_classmethod,  # noqa: PLC2701
)
from pytorch_lightning.utilities.types import STEP_OUTPUT, OptimizerLRScheduler
from structlog import get_logger
from tensordict import TensorDict
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rmind.components.base import TensorTree
from rmind.components.containers import ModuleDict
from rmind.components.objectives.base import ObjectivePredictionKey
from rmind.config import HydraConfig
from rmind.utils._wandb import LoadableFromArtifact

logger = get_logger(__name__)

INTERNAL_STEP_OUTPUT_KEY = "_internal"


class LRSchedulerHydraConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    interval: Literal["epoch", "step"]
    scheduler: HydraConfig[LRScheduler]


class InitWeightsConfig(BaseModel):
    """Weights-only initialisation for a NEW run (fine-tuning): the model is built from the run's own
    config, then the checkpoint's `state_dict` is loaded into it. Unlike `ckpt_path` (resume), no
    optimizer / scheduler / step state is restored."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    artifact: str | None = None
    ckpt_path: str | None = None
    filename: str = "model.ckpt"
    strict: bool = True
    # module paths that are new in this model (not in the checkpoint) and start from their fresh initialisation
    new_modules: tuple[str, ...] = ()


class LoraConfig(BaseModel):
    """LoRA adapters on the Linear / MultiheadAttention weights under `targets` (module paths)."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    targets: tuple[str, ...]
    rank: int = 16
    alpha: float = 32.0


class PredictionConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    objectives: set[ObjectivePredictionKey] = Field(default_factory=set)


class ControlTransformer(pl.LightningModule, LoadableFromArtifact):
    episode_builder: Module
    encoder: Module
    objectives: ModuleDict
    optimizer: HydraConfig[Optimizer] | None = None
    lr_scheduler: LRSchedulerHydraConfig | None = None
    prediction_config: PredictionConfig

    @validate_call
    def __init__(  # noqa: PLR0913
        self,
        *,
        episode_builder: HydraConfig[Module] | InstanceOf[Module],
        encoder: HydraConfig[Module] | InstanceOf[Module],
        objectives: HydraConfig[ModuleDict] | InstanceOf[ModuleDict],
        optimizer: HydraConfig[Optimizer] | None = None,
        lr_scheduler: LRSchedulerHydraConfig | None = None,
        prediction_config: Annotated[
            PredictionConfig, Field(default_factory=PredictionConfig)
        ],
        init_weights: InitWeightsConfig | None = None,
        trainable: tuple[str, ...] | None = None,
        lora: LoraConfig | None = None,
        train_objectives: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()

        hparams = {}

        if isinstance(episode_builder, HydraConfig):
            hparams["episode_builder"] = episode_builder.model_dump()
            episode_builder = episode_builder.instantiate()

        self.episode_builder = episode_builder

        if isinstance(encoder, HydraConfig):
            hparams["encoder"] = encoder.model_dump()
            encoder = encoder.instantiate()

        self.encoder: HydraConfig[Module] | InstanceOf[Module] = encoder

        if isinstance(objectives, HydraConfig):
            hparams["objectives"] = objectives.model_dump()
            objectives = objectives.instantiate()

        self.objectives = objectives

        if optimizer is not None:
            hparams["optimizer"] = optimizer.model_dump()

        self.optimizer: HydraConfig[Optimizer] | None = optimizer

        if lr_scheduler is not None:
            hparams["lr_scheduler"] = lr_scheduler.model_dump()

        self.lr_scheduler: LRSchedulerHydraConfig | None = lr_scheduler

        self.prediction_config = prediction_config

        # `trainable` is kept in the hparams (a fine-tuned checkpoint stays frozen the same way when
        # training resumes); `init_weights` is not: loading the fine-tuned checkpoint later must not
        # fetch and load the source weights again
        if trainable is not None:
            hparams["trainable"] = list(trainable)
        if lora is not None:
            hparams["lora"] = lora.model_dump()
        if train_objectives is not None:
            hparams["train_objectives"] = list(train_objectives)

        self.save_hyperparameters(hparams)

        # applied in `setup` (fully built model: subclasses such as Zero add modules after this
        # __init__), before `configure_optimizers`
        self._init_weights = init_weights
        self.trainable = trainable
        self.lora = lora
        # objectives run (and summed into the loss) in training / validation; None = all
        self.train_objectives = train_objectives
        self._finetune_applied = False
        self.apply_lora()

    def apply_lora(self) -> None:
        """Register the LoRA adapters (idempotent). Called at the end of __init__ here and again by
        subclasses that add modules afterwards (Zero's latent), so a checkpoint's state_dict, which has
        the adapted layout, loads straight back."""
        if self.lora is not None:
            from rmind.components.lora import apply_lora  # noqa: PLC0415

            apply_lora(self, self.lora.targets, rank=self.lora.rank, alpha=self.lora.alpha)

    def active_objectives(self) -> dict[str, Module]:
        if self.train_objectives is None:
            return dict(self.objectives.items())
        return {k: v for k, v in self.objectives.items() if k in self.train_objectives}

    @override
    def setup(self, stage: str) -> None:
        super().setup(stage)
        self.apply_finetune_setup()

    def apply_finetune_setup(self) -> None:
        """Load `init_weights` and freeze all but `trainable` (once)."""
        if self._finetune_applied:
            return
        if self._init_weights is not None:
            self._load_init_weights(self._init_weights)
        if self.trainable is not None:
            self._freeze_except(self.trainable)
        self._finetune_applied = True

    def _load_init_weights(self, cfg: InitWeightsConfig) -> None:
        if (cfg.artifact is None) == (cfg.ckpt_path is None):
            msg = "init_weights: set exactly one of `artifact` or `ckpt_path`"
            raise ValueError(msg)
        if cfg.artifact is not None:
            import wandb  # noqa: PLC0415

            run = wandb.run
            artifact = (
                run.use_artifact(cfg.artifact)
                if run is not None and not run.disabled
                else wandb.Api().artifact(cfg.artifact, type="model")
            )
            path = str(Path(artifact.download()) / cfg.filename)
        else:
            path = cfg.ckpt_path
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        if self.lora is not None:
            from rmind.components.lora import remap_to_parametrized  # noqa: PLC0415

            state = remap_to_parametrized(state, set(self.state_dict()))
        result = self.load_state_dict(state, strict=False)
        # fresh LoRA adapters and declared new modules are expected to be missing
        missing = [
            k for k in result.missing_keys
            if ".lora_" not in k and not any(k.startswith(f"{m}.") for m in cfg.new_modules)
        ]
        if cfg.strict and (missing or result.unexpected_keys):
            msg = f"init_weights: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
            raise RuntimeError(msg)
        logger.info(
            "loaded init weights",
            source=cfg.artifact or cfg.ckpt_path,
            missing=len(missing),
            unexpected=len(result.unexpected_keys),
            lora_adapters=sum(".lora_A" in k for k in result.missing_keys),
        )

    def _freeze_except(self, trainable: tuple[str, ...]) -> None:
        """Only parameters under the `trainable` module paths (e.g. `objectives.trajectory`) train."""
        matched = set()
        n_train = 0
        n_lora = 0
        for name, param in self.named_parameters():
            if ".lora_" in name:  # LoRA adapters always train; their base weight (`.original`) stays frozen
                param.requires_grad_(True)
                n_lora += param.numel()
                continue
            hit = next((t for t in trainable if name == t or name.startswith(f"{t}.")), None)
            param.requires_grad_(hit is not None)
            if hit is not None:
                matched.add(hit)
                n_train += param.numel()
        if unmatched := set(trainable) - matched:
            msg = f"trainable: no parameters under {sorted(unmatched)}"
            raise ValueError(msg)
        logger.info(
            "frozen all but",
            trainable=list(trainable),
            trainable_params=n_train,
            lora_params=n_lora,
            total_params=sum(p.numel() for p in self.parameters()),
        )

    @override
    def train(self, mode: bool = True) -> Self:
        """With `trainable` set, frozen modules stay in eval mode (no dropout) while the rest trains,
        so the frozen backbone computes the same features it does at inference."""
        super().train(mode)
        if mode and getattr(self, "trainable", None) is not None:
            done: list[str] = []
            for name, module in self.named_modules():
                if not name or any(name.startswith(f"{d}.") for d in done):
                    continue
                params = list(module.parameters())
                if params and not any(p.requires_grad for p in params):
                    module.eval()
                    done.append(name)
        return self

    @override
    @_restricted_classmethod
    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    def load_from_checkpoint(
        cls,  # noqa: N805
        checkpoint_path: _PATH,
        *,
        map_location: _MAP_LOCATION_TYPE = None,
        hparams_file: _PATH | None = None,
        strict: bool | None = None,
        hparams_jq: Annotated[jq._Program, BeforeValidator(jq.compile)] | None = None,
        weights_only: bool | None = False,
        **kwargs: Any,
    ) -> Self:  # ty:ignore[invalid-method-override]
        if hparams_jq is None:
            return super().load_from_checkpoint(
                checkpoint_path=checkpoint_path,
                map_location=map_location,
                hparams_file=hparams_file,
                weights_only=weights_only,
                strict=strict,
                **kwargs,
            )

        with pl_legacy_patch():
            checkpoint = pl_load(
                checkpoint_path, map_location=map_location, weights_only=weights_only
            )

        # convert legacy checkpoints to the new format
        checkpoint = _pl_migrate_checkpoint(checkpoint, checkpoint_path=checkpoint_path)

        hparams = checkpoint[cls.CHECKPOINT_HYPER_PARAMS_KEY]
        hparams_container = OmegaConf.to_container(
            OmegaConf.create(hparams), resolve=False, throw_on_missing=False
        )
        hparams_container_updated = hparams_jq.input_value(hparams_container).first()

        for diff in (
            DeepDiff(hparams_container, hparams_container_updated, view="tree")
            .pretty()
            .splitlines()
        ):
            logger.debug("hparams updated", diff=diff)

        checkpoint[cls.CHECKPOINT_HYPER_PARAMS_KEY] = OmegaConf.create(
            hparams_container_updated
        )

        model = _load_state(cls, checkpoint, strict=strict, **kwargs)
        state_dict = checkpoint["state_dict"]
        if not state_dict:
            rank_zero_warn(
                f"The state dict in {checkpoint_path!r} contains no parameters."
            )
            return model  # ty:ignore[invalid-return-type]

        device = next(
            (t for t in state_dict.values() if isinstance(t, torch.Tensor)),
            torch.tensor(0),
        ).device

        return model.to(device)  # ty:ignore[invalid-return-type, unresolved-attribute]

    @override
    def training_step(self, batch: dict[str, Any], batch_idx: int) -> STEP_OUTPUT:
        if (
            hasattr(self.episode_builder, "token_mask")
            and self.episode_builder.token_mask is not None
        ):
            self.episode_builder.token_mask.set_epoch(self.current_epoch)

        episode = self.episode_builder(batch)
        embedding = self.encoder(
            src=episode.embeddings_flattened, mask=episode.attention_mask
        )

        metrics = TensorDict({
            name: objective.compute_metrics(episode=episode, embedding=embedding)  # ty:ignore[call-non-callable]
            for name, objective in self.active_objectives().items()
        })

        losses = metrics.select(*((k, "loss") for k in metrics.keys()))  # noqa: SIM118
        loss_total = losses.sum(reduce=True)
        metrics["loss", "total"] = loss_total

        self.log_dict(
            {
                "/".join(["train", *k]): v
                for k, v in metrics.detach().items(
                    include_nested=True, leaves_only=True
                )
                if not any(part.startswith("_") for part in k)
            },
            sync_dist=True,
        )

        outputs = {"loss": metrics["loss", "total"]} | metrics.select(
            *(
                (obj_name, "_artifacts")
                for obj_name, metric in metrics.items()
                if "_artifacts" in metric
            )
        ).to_dict()

        if self.current_epoch == 0 and batch_idx == 0:
            outputs[INTERNAL_STEP_OUTPUT_KEY] = {"episode": episode.detach()}

        return outputs

    @override
    def validation_step(self, batch: dict[str, Any], _batch_idx: int) -> STEP_OUTPUT:
        episode = self.episode_builder(batch)
        embedding = self.encoder(
            src=episode.embeddings_flattened, mask=episode.attention_mask
        )
        metrics = TensorDict({
            name: objective.compute_metrics(episode=episode, embedding=embedding)  # ty:ignore[call-non-callable]
            for name, objective in self.active_objectives().items()
        })

        losses = metrics.select(*((k, "loss") for k in metrics.keys()))  # noqa: SIM118
        loss_total = losses.sum(reduce=True)
        metrics["loss", "total"] = loss_total

        if not self.trainer.sanity_checking:
            self.log_dict(
                {
                    "/".join(["val", *k]): v
                    for k, v in metrics.items(include_nested=True, leaves_only=True)
                    if not any(part.startswith("_") for part in k)
                },  # ty:ignore[invalid-argument-type]
                sync_dist=True,
            )

        return {"loss": metrics["loss", "total"]} | metrics.select(
            *(
                (obj_name, "_artifacts")
                for obj_name, metric in metrics.items()
                if "_artifacts" in metric
            )
        ).to_dict()

    @override
    def predict_step(self, batch: dict[str, Any]) -> TensorDict:
        episode = self.episode_builder(batch)
        embedding = self.encoder(
            src=episode.embeddings_flattened, mask=episode.attention_mask
        )
        objectives_predictions = {
            name: objective.predict(
                episode=episode,
                embedding=embedding,
                keys=frozenset(self.prediction_config.objectives),
                tokenizers=self.episode_builder.tokenizers,
            )  # ty:ignore[call-non-callable]
            for name, objective in self.objectives.items()
        }
        return TensorDict(objectives_predictions).auto_batch_size_(1)  # ty:ignore[invalid-argument-type]

    @override
    def forward(self, batch: TensorTree) -> TensorTree | TensorDict:
        episode = self.episode_builder(batch)
        embedding = self.encoder(
            src=episode.embeddings_flattened, mask=episode.attention_mask
        )

        outputs = {
            name: objective(episode=episode, embedding=embedding)
            for name, objective in self.objectives.items()
        }

        return TensorDict(outputs)  # ty:ignore[invalid-argument-type]

    @override
    def configure_optimizers(self) -> OptimizerLRScheduler:
        if self.optimizer is not None:
            from rmind.components import optimizers  # noqa: PLC0415

            match self.optimizer.target:
                case optimizers.SelectiveAdamW:
                    optimizer = self.optimizer.instantiate(module=self)

                case _:
                    optimizer = self.optimizer.instantiate(params=self.parameters())

        else:
            msg = "optimizer not specified"
            raise ValueError(msg)

        if self.lr_scheduler is not None:
            scheduler = self.lr_scheduler.scheduler.instantiate(optimizer=optimizer)
            lr_scheduler = {"scheduler": scheduler} | self.lr_scheduler.model_dump(
                exclude={"scheduler"}
            )

            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

        return {"optimizer": optimizer}
