"""How close a predicted chunk brings the truck to the hall, differentiably: for a training penalty (train_gt_flow.py --penalty).

`drive` is the D12's controller in cradle (linde_sim/controller, embodiments/D12/params.toml): lever to speed, the
acceleration and the steering rate, then the kinematics of the fork end. `Hall` is cradle's map of the hall as
signed distances (gt/hall_field.py: low, up to 1.3 m, for forks, legs and the carried pallet; all, up to 2.6 m, for
mast and body; below zero inside obstacles, which leads a way out). A carried pallet stays inside the outline of the forks and legs.
"""

import math

import numpy as np
import torch
from torch import Tensor

STEP_S, ROWS = 1 / 10, 3  # one step for three rows of a 30 Hz chunk
WHEELBASE_M = 1.6026
TOP_MPS, LEVER_EXPONENT = 11 / 3.6, 2.2
ACCEL, BRAKE = 0.525, 0.9  # m/s^2
CORNER_ACCEL, CORNER_MPS = 0.05, 0.58
STEER_DEG = 67.0  # at full command
STEER_RATE, STEER_RATE_MOVING, MOVING_MPS = 90.0, 25.0, 1.0  # deg/s, deg/s, m/s
# the outline: from, to along the truck from the fork end to the drive end (m), half width, the map's layer
PARTS = ((-0.21, 1.03, 0.405, "low"), (1.03, 2.35, 0.425, "all"))
SPACING_M = 0.12


def limited(value: Tensor, target: Tensor, change: Tensor) -> Tensor:
    return value + (target - value).clamp(-change, change)


def drive(state: Tensor, actions: Tensor) -> Tensor:
    """state (b, >= 5): x, y, yaw of the fork end toward the forks, speed (+ drive end first), steering angle (deg);
    actions (b, t, >= 2): traction, steering in [-1, 1] at 30 Hz -> the poses (b, t / ROWS, 3), one per STEP_S."""
    x, y, yaw, speed, steer = state[:, :5].unbind(-1)
    poses, actions = [], actions[:, ROWS // 2 :: ROWS]
    for k in range(actions.shape[1]):
        lever, wanted = (
            -actions[:, k, 0].clamp(-1, 1),
            -STEER_DEG * actions[:, k, 1].clamp(-1, 1),
        )
        moving = (speed.abs() / MOVING_MPS).clamp(max=1)
        rate = STEER_RATE + (STEER_RATE_MOVING - STEER_RATE) * moving
        steer = limited(steer, wanted, rate * STEP_S)
        turn = torch.maximum(steer.abs(), wanted.abs()).clamp(0.1, 85).deg2rad().tan()
        corner = (CORNER_ACCEL * WHEELBASE_M / turn).sqrt().clamp(CORNER_MPS, TOP_MPS)
        size = torch.minimum(
            TOP_MPS * lever.abs().clamp_min(1e-4) ** LEVER_EXPONENT, corner
        )
        target = size * lever.sign()
        faster = (target * speed >= 0) & (target.abs() > speed.abs())
        target = torch.where(target * speed < 0, torch.zeros_like(target), target)
        speed = limited(
            speed, target, torch.where(faster, ACCEL * STEP_S, BRAKE * STEP_S)
        )
        x = torch.sub(x, speed * yaw.cos() * STEP_S)
        y = torch.sub(y, speed * yaw.sin() * STEP_S)
        yaw = torch.add(yaw, speed * steer.deg2rad().tan() / WHEELBASE_M * STEP_S)
        poses.append(torch.stack([x, y, yaw], dim=-1))
    return torch.stack(poses, dim=1)


class Hall:
    def __init__(self, path: str, device: str = "cuda") -> None:
        scan = np.load(path)
        self.lo = torch.tensor(scan["lo"], dtype=torch.float32, device=device)
        self.size = torch.tensor(scan["all"].shape, device=device) * float(scan["cell"])
        self.parts = []
        for start, end, half, layer in PARTS:
            along = np.linspace(start, end, math.ceil((end - start) / SPACING_M) + 1)
            across = np.linspace(-half, half, math.ceil(2 * half / SPACING_M) + 1)
            outline = np.concatenate([
                *(np.stack([along, np.full_like(along, s)], -1) for s in (-half, half)),
                *(
                    np.stack([np.full_like(across, s), across], -1)
                    for s in (start, end)
                ),
            ])
            self.parts.append((
                torch.tensor(scan[layer], dtype=torch.float32, device=device)[
                    None, None
                ],
                torch.tensor(outline, dtype=torch.float32, device=device),
            ))

    def clearance(self, poses: Tensor) -> Tensor:
        """The outline's points' distances (m) to the hall at poses (..., 3) -> (..., points)."""
        flat = poses.reshape(-1, 3)
        cos, sin = flat[:, 2, None].cos(), flat[:, 2, None].sin()
        out = []
        for field, outline in self.parts:
            # along the truck is away from the forks
            along, across = -outline[:, 0], -outline[:, 1]
            at = torch.stack(
                [
                    flat[:, :1] + cos * along - sin * across,
                    flat[:, 1:2] + sin * along + cos * across,
                ],
                dim=-1,
            )
            grid = ((at - self.lo) / self.size * 2 - 1).flip(-1)[None]
            out.append(
                torch.nn.functional.grid_sample(
                    field, grid, padding_mode="border", align_corners=False
                )[0, 0]
            )
        return torch.cat(out, dim=-1).reshape(*poses.shape[:-1], -1)

    def gaps(self, state: Tensor, actions: Tensor) -> Tensor:
        """The outline's smallest distance (m) to the hall along the chunks' ways (b, steps)."""
        return self.clearance(drive(state, actions)).amin(-1)
