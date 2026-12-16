import math
from collections.abc import Sequence
from typing import Any, override

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback


class PoseNoise(Callback):
    """Tells the model wrong poses while it trains; pictures and actions stay true.

    `columns` of `batch["data"]` are ego-frame poses `(b, t, [fwd m, lat m, cos, sin,
    ...])`. Each sample draws one size, uniform between 0 and the maximum, and for each
    pose one normal error with that standard deviation: along and across its own heading
    (`max_std_m`) and in its turn (`max_std_deg`), the same at all time steps. A pose
    without a heading (cos = sin = 0) stays as it is.
    """

    def __init__(
        self, *, columns: Sequence[str], max_std_m: float, max_std_deg: float
    ) -> None:
        super().__init__()
        self.columns = columns
        self.max_std = (max_std_m, max_std_m, math.radians(max_std_deg))

    @override
    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        poses = torch.stack([batch["data"][column][..., :4] for column in self.columns])
        position, heading = poses.split(2, dim=-1)
        left = torch.stack([-heading[..., 1], heading[..., 0]], dim=-1)
        count, samples = poses.shape[:2]
        std = poses.new_tensor(self.max_std) * torch.rand(
            samples, 1, 1, device=poses.device
        )
        error = std * torch.randn(count, samples, 1, 3, device=poses.device)
        along, across, turn = error.split(1, dim=-1)
        wrong = torch.cat(
            [
                position + along * heading + across * left,
                turn.cos() * heading + turn.sin() * left,
            ],
            dim=-1,
        )
        for column, pose in zip(self.columns, wrong, strict=True):
            batch["data"][column][..., :4] = pose
