"""A trained D12 FM checkpoint as a closed-loop policy: raw observations to a 30 Hz chunk.

    policy = D12Policy.load("<model dir>/checkpoints/last.ckpt")
    actions = policy(observations)  # (b, policy.horizon, 3)

The checkpoint is the plain Lightning one, encoder weights included, whether it was
trained on images or on cached patches. All `policy.horizon` actions are valid and
`actions[:, 0]` belongs to the newest observation's time; a runner must not go past them
(6 actions = one 5 Hz period for the `debug` preset, 50 for the others).
"""

from os import PathLike
from typing import Final, Self, TypedDict

import torch
from torch import Tensor

from rmind.models.patch_policy_continuous import PatchPolicyContinuous

GOAL_SCALE_M: Final = 10.0
FORK_HEIGHT_SCALE_M: Final = 2.3


class D12Observations(TypedDict):
    """`D12Policy.history` steps at `D12Policy.observation_hz`, oldest first, per batch
    element. Poses are world [x m, y m, yaw rad], a NaN yaw is unknown."""

    images: dict[str, Tensor]  # camera -> (b, t, 144, 256, 3) uint8 RGB
    speed: Tensor  # (b, t) km/h as `lindelot/vehicle_state.speed`, signed like traction
    fork_above_300: Tensor  # (b, t) bool
    fork_height: Tensor  # (b, t, 3) [height m, sigma m, valid]
    ego: Tensor  # (b, t, 3) fork end, yaw toward the forks
    pallet: Tensor  # (b, t, 3) its tag (0.5 m from the centre along +x), yaw of its +x
    dropoff: Tensor  # (b, t, 3) where the pallet's CENTRE shall end up, yaw of its +x


def relative_pose(ego: Tensor, target: Tensor) -> Tensor:
    """[fwd m, lat m, cos, sin, valid] of world poses `(..., 3)`: the columns
    `relative_*_pose_m` of `config/_templates/dataset/palletjack/d12.lib.yml`."""
    x, y, _ = (target - ego).unbind(-1)
    yaw = ego[..., 2]
    position = torch.stack(
        [yaw.cos() * x + yaw.sin() * y, yaw.cos() * y - yaw.sin() * x], dim=-1
    )
    turn = target[..., 2] - yaw
    heading = torch.stack([turn.cos(), turn.sin(), torch.ones_like(turn)], dim=-1)
    return torch.cat([position, heading.where(turn.isfinite()[..., None], 0.0)], dim=-1)


def scaled(pose: Tensor) -> Tensor:
    """The columns `relative_*_pose`: the position / 10 m, cut to [-1, 1]."""
    return torch.cat(
        [(pose[..., :2] / GOAL_SCALE_M).clamp(-1, 1), pose[..., 2:]], dim=-1
    )


class D12Policy:
    history: Final = 6
    observation_hz: Final = 5
    action_hz: Final = 30
    action_names: Final = ("traction", "steering", "fork1")

    def __init__(self, model: PatchPolicyContinuous) -> None:
        self.model = model.eval()
        self.horizon = model.action_horizon
        self.cameras = model.cameras

    @classmethod
    def load(cls, checkpoint: str | PathLike[str], device: str = "cuda") -> Self:
        return cls(
            PatchPolicyContinuous.load_from_checkpoint(
                checkpoint, map_location=device, weights_only=False
            )
        )

    @torch.inference_mode()
    def __call__(
        self, observations: D12Observations, noise: Tensor | None = None
    ) -> Tensor:
        """Actions `(b, horizon, 3)` in [-1, 1]. `noise` `(b, horizon * 3)` is the flow's
        start: fresh normal samples by default, zeros for a deterministic policy."""
        device = self.model.device
        state = {
            name: observations[name].to(device, torch.float32)
            for name in (
                "speed",
                "fork_above_300",
                "fork_height",
                "ego",
                "pallet",
                "dropoff",
            )
        }
        scale = state["fork_height"].new_tensor([
            FORK_HEIGHT_SCALE_M,
            FORK_HEIGHT_SCALE_M,
            1.0,
        ])
        pallet = relative_pose(state["ego"], state["pallet"])
        dropoff = relative_pose(state["ego"], state["dropoff"])
        batch = {
            "data": {
                **{
                    name: observations["images"][name].to(device)
                    for name in self.cameras
                },
                "speed": state["speed"],
                "fork_above_300": state["fork_above_300"],
                "fork_height": (state["fork_height"] / scale)
                * state["fork_height"][..., 2:],
                "relative_ego_pos": scaled(pallet)[..., :2],
                "relative_dropoff_pos": scaled(dropoff)[..., :2],
                "relative_pallet_pose": scaled(pallet),
                "relative_dropoff_pose": scaled(dropoff),
                "relative_pallet_pose_m": pallet,
                "relative_dropoff_pose_m": dropoff,
            }
        }
        features = self.model.features(batch)[:, -1]
        actions = self.model.fm_sample(features, x0=noise)
        return (actions * self.model.action_std + self.model.action_mean).clamp(-1, 1)
