"""A trained D12 FM checkpoint as a closed-loop policy: raw observations to a 30 Hz chunk.

    policy = D12Policy.load("<model dir>/checkpoints/last.ckpt")
    actions = policy(observations)  # (b, policy.horizon, 3)

The checkpoint is the plain Lightning one, encoder weights included, whether it was
trained on images or on cached patches. All `policy.horizon` actions are valid and
`actions[:, 0]` belongs to the newest observation's time; a runner must not go past them
(6 actions = one 5 Hz period for the `debug` preset, 50 for the others).

New models take the pose of the pallet's CENTRE; the older ones without `GoalAxis` (V2F10,
PF10) took its tag's, which is derived here. Checkpoints with an earlier axis encoding do
not load: evaluate them with the commit in their `meta.json`.
"""

from os import PathLike
from typing import Final, NotRequired, Self, TypedDict

import torch
from torch import Tensor

from rmind.data.d12 import TURNING_POSE, WHEEL_ANGLE
from rmind.models.patch_policy_continuous import PatchPolicyContinuous

GOAL_SCALE_M: Final = 10.0
PALLET_TAG_OFFSET_M: Final = 0.5  # the sim pallet's tag, from its centre along +x
FORK_HEIGHT_SCALE_M: Final = 2.3


class D12Observations(TypedDict):
    """`D12Policy.history` steps at `D12Policy.observation_hz`, oldest first, per batch
    element. Poses are world [x m, y m, yaw rad], a NaN yaw is unknown."""

    images: dict[str, Tensor]  # camera -> (b, t, 144, 256, 3) uint8 RGB
    speed: Tensor  # (b, t) km/h as `lindelot/vehicle_state.speed`, signed like traction
    fork_above_300: Tensor  # (b, t) bool
    fork_height: Tensor  # (b, t, 3) [height m, sigma m, valid]
    ego: Tensor  # (b, t, 3) fork end, yaw toward the forks
    pallet: Tensor  # (b, t, 3) its centre, yaw of its +x
    dropoff: Tensor  # (b, t, 3) where the pallet's CENTRE shall end up, yaw of its +x
    wheel_angle: NotRequired[Tensor]  # (b, t) deg, measured, + = left; `--wheel-angle`
    # (b, t, 3) the fork end where the planned route turns round before the goal, and
    # (b, t) bool, the pallet is carried and the truck has yet to turn; `--turning-pose`
    turn: NotRequired[Tensor]
    turn_ahead: NotRequired[Tensor]
    # (b, t) world yaw of the forks once inside the pallet: its own or the opposite one;
    # `--fork-entry`
    entry_yaw: NotRequired[Tensor]
    # (b, t) bool, the forks have been above 300 mm since the mission's start; with
    # `entry_yaw` for `--fork-entry until-lift`
    lifted: NotRequired[Tensor]


def relative_pose(ego: Tensor, target: Tensor) -> Tensor:
    """[fwd m, lat m, cos, sin, valid] of world poses `(..., 3)`: the columns
    `relative_pallet_centre_pose_m` and `relative_dropoff_pose_m` of
    `config/_templates/dataset/palletjack/d12.lib.yml`."""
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
        tag = pallet.clone()
        tag[..., :2] += PALLET_TAG_OFFSET_M * pallet[..., 2:4]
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
                "relative_ego_pos": scaled(tag)[..., :2],
                "relative_dropoff_pos": scaled(dropoff)[..., :2],
                "relative_pallet_pose": scaled(tag),
                "relative_dropoff_pose": scaled(dropoff),
                "relative_pallet_centre_pose_m": pallet,
                "relative_dropoff_pose_m": dropoff,
            }
        }
        if "entry_yaw" in observations:
            entry = state["pallet"].clone()
            entry[..., 2] = observations["entry_yaw"].to(device, torch.float32)
            entry = relative_pose(state["ego"], entry)
            batch["data"]["relative_pallet_entry_pose_m"] = entry
            if "lifted" in observations:
                told = 1 - observations["lifted"].to(entry)[..., None]
                batch["data"]["relative_pallet_entry_until_lift_pose_m"] = torch.cat(
                    [entry, told], dim=-1
                )
        if "wheel_angle" in self.model.observations:
            angle = observations["wheel_angle"].to(device, torch.float32)
            batch["data"]["wheel_angle"] = angle * WHEEL_ANGLE["wheel_angle"].scale
        if TURNING_POSE in self.model.observations:
            turn = relative_pose(state["ego"], observations["turn"].to(state["ego"]))
            shown = observations["turn_ahead"].to(turn)[..., None]
            batch["data"][TURNING_POSE] = shown * turn
        features = self.model.features(batch)[:, -1]
        actions = self.model.fm_sample(features, x0=noise)
        return (actions * self.model.action_std + self.model.action_mean).clamp(-1, 1)
