import math
from typing import Any, override

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback


class PoseNoise(Callback):
    """Tells the model a wrong pose of the pallet while it trains; pictures, actions and
    the goal, which no camera shows, stay true.

    `column` of `batch["data"]` is an ego-frame pose `(b, t, [fwd m, lat m, cos, sin,
    ...])`. Each sample draws a size, uniform between 0 and the maximum, and one normal
    error with that standard deviation: along and across the pose's own heading
    (`max_std_m`) and in its turn (`max_std_deg`), the same at all time steps. A pose
    without a heading (cos = sin = 0) stays as it is.
    """

    def __init__(self, *, column: str, max_std_m: float, max_std_deg: float) -> None:
        super().__init__()
        self.column = column
        self.max_std = (max_std_m, max_std_m, math.radians(max_std_deg))

    @override
    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        pose = batch["data"][self.column]
        position, heading = pose[..., :4].split(2, dim=-1)
        left = torch.stack([-heading[..., 1], heading[..., 0]], dim=-1)
        samples = len(pose)
        std = pose.new_tensor(self.max_std) * torch.rand(
            samples, 1, 1, device=pose.device
        )
        error = std * torch.randn(samples, 1, 3, device=pose.device)
        along, across, turn = error.split(1, dim=-1)
        pose[..., :4] = torch.cat(
            [
                position + along * heading + across * left,
                turn.cos() * heading + turn.sin() * left,
            ],
            dim=-1,
        )
