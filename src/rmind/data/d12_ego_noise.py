import math
from typing import Any, Final, override

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback

# Ariadne's truck pose minus the simulator's, in the truck's frame: 34,989 observations of
# 146 closed-loop drives (ml1023/bench/policy_eval/{B_L0_seeds,Ca_L0_map,D_L0_map}),
# without errors above 0.5 m (wrong locks)
STD: Final = (0.027, 0.038, math.radians(0.07))  # fwd m, left m, yaw
STEP_CORRELATION: Final = 0.93  # from one 0.2 s observation to the next


class EgoNoise(Callback):
    """Moves the goal as a wrong truck pose moves it, while the model trains.

    `column` of `batch["data"]` is an ego-frame pose `(b, t, [fwd m, lat m, cos, sin,
    ...])`. Its truck pose gets a Gaussian AR(1) error over the `t` observations, drawn
    anew for every sample. The pallet's pose is left alone: the error of
    `rmind.scripts.told_pallet_d12` holds the truck pose's share.
    """

    def __init__(self, *, column: str) -> None:
        super().__init__()
        self.column = column

    @override
    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        pose = batch["data"][self.column]
        error = torch.randn(*pose.shape[:2], 3, device=pose.device)
        for step in range(1, error.shape[1]):
            error[:, step] = (
                STEP_CORRELATION * error[:, step - 1]
                + math.sqrt(1 - STEP_CORRELATION**2) * error[:, step]
            )
        error *= error.new_tensor(STD)
        position, heading = pose[..., :4].split(2, dim=-1)
        cos, sin = error[..., 2].cos(), error[..., 2].sin()
        to_wrong = torch.stack([cos, sin, -sin, cos], dim=-1).unflatten(-1, (2, 2))
        vectors = torch.stack([position - error[..., :2], heading], dim=-1)
        pose[..., :4] = (to_wrong @ vectors).mT.flatten(-2)
