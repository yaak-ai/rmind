"""Train the ML-1023 ground-truth policy with flow matching instead of an L1 error, as the camera models are trained.

train_gt_policy.py predicts a median per action: where demonstrations of similar states drive off in opposite directions,
that is close to zero and the truck stands. A flow keeps the directions apart. The same windows, steps, seeds and held-out
episodes; cradle's fast/policies/gt_flow.py runs the result in NumPy.

    uv run --extra train python -m rmind.scripts.train_gt_flow --windows windows.npz --out <dir>/<name>
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from structlog import get_logger
from torch import nn

logger = get_logger(__name__)

FREQUENCIES = 8


def time_features(t: torch.Tensor) -> torch.Tensor:
    angles = t * torch.pi * 2 ** torch.arange(FREQUENCIES, device=t.device)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--val-share", type=float, default=0.1, help="of the episodes")
    parser.add_argument("--seed", type=int, default=0)
    args, started = parser.parse_args(), time.monotonic()
    torch.manual_seed(args.seed)
    data = np.load(args.windows)
    x, y, episode = (torch.from_numpy(data[k]).cuda() for k in ("x", "y", "episode"))
    episodes = int(episode.max()) + 1
    held_out = torch.randperm(episodes, device="cuda")[
        : round(args.val_share * episodes)
    ]
    val = torch.isin(episode, held_out)
    mean, std = x[~val].mean((0, 1)), x[~val].std((0, 1)).clamp_min(1e-3)
    scale = y[~val].std((0, 1)).clamp_min(1e-3)
    train_x, train_y, val_x, val_y = x[~val], y[~val], x[val], y[val]

    actions = y[0].numel()
    sizes = [x[0].numel() + actions + 2 * FREQUENCIES, *[args.width] * args.depth]
    model = nn.Sequential(
        *(
            m
            for a, b in itertools.pairwise(sizes)
            for m in (nn.Linear(a, b), nn.ReLU())
        ),
        nn.Linear(args.width, actions),
    ).cuda()
    averaged = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.steps, pct_start=0.05
    )

    def loss(net: nn.Module, seen: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        target = (chunk / scale).flatten(1)
        noise, t = torch.randn_like(target), torch.rand(len(target), 1, device="cuda")
        at = (1 - t) * noise + t * target
        flow = net(
            torch.cat([((seen - mean) / std).flatten(1), at, time_features(t)], dim=-1)
        )
        return (flow - (target - noise)).square().mean()

    for step in range(1, args.steps + 1):
        batch = torch.randint(len(train_x), (args.batch,), device="cuda")
        train_loss = loss(model, train_x[batch], train_y[batch])
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        schedule.step()
        averaged.update_parameters(model)
        if step % (args.steps // 10) == 0:
            with torch.inference_mode():
                some = torch.randint(len(val_x), (16_384,), device="cuda")
                log = {
                    "train": train_loss.item(),
                    "val": loss(averaged, val_x[some], val_y[some]).item(),
                }
            logger.info("step", step=step, s=round(time.monotonic() - started), **log)

    layers = [m for m in averaged.module if isinstance(m, nn.Linear)]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "policy.npz",
        encoding=str(data["encoding"]),
        step=args.steps,
        history=x.shape[1],
        layers=len(layers),
        mean=mean.cpu().numpy(),
        std=std.cpu().numpy(),
        scale=scale.cpu().numpy(),
        frequencies=FREQUENCIES,
        **{
            f"{k}{i}": getattr(m, k).detach().cpu().numpy()
            for i, m in enumerate(layers)
            for k in ("weight", "bias")
        },
    )
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    meta |= {
        "datasets": data["datasets"].tolist(),
        "train_windows": len(train_x),
        "val": log,
        "wall_s": time.monotonic() - started,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
