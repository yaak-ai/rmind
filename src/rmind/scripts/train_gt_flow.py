"""Train the ML-1023 ground-truth policy with flow matching instead of an L1 error, as the camera models are trained.

train_gt_policy.py predicts a median per action: where demonstrations of similar states drive off in opposite directions,
that is close to zero and the truck stands. A flow keeps the directions apart. The same windows, steps, seeds and held-out
episodes; cradle's fast/policies/gt_flow.py runs the result in NumPy.

    uv run --extra train python -m rmind.scripts.train_gt_flow --windows windows.npz --out <dir>/<name>

--penalty adds gt_hall.py's: the chunk the flow points to must not bring the truck closer to the hall than --margin.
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

from rmind.scripts.gt_hall import Hall

logger = get_logger(__name__)

FREQUENCIES = 8
# the penalty: windows per step, every how many steps, how near the hall their demonstrated way comes (m), and the flow's times it looks at
NEAR_BATCH, EVERY, NEAR_M, LATE = 512, 4, 1.2, 0.5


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
    parser.add_argument("--penalty", type=float, default=0.0, help="its weight")
    parser.add_argument("--margin", type=float, default=0.3, help="m")
    parser.add_argument("--hall", type=Path, help="cradle's gt/hall_field.py")
    parser.add_argument(
        "--own",
        type=Path,
        help="windows a policy drove, without labels: the penalty there too",
    )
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
    torch.cuda.empty_cache()
    train_rows, val_rows = (~val).nonzero()[:, 0], val.nonzero()[:, 0]
    if args.hall:
        hall, state = Hall(str(args.hall)), torch.from_numpy(data["state"]).cuda()
        # the demonstrated ways' gaps; only where one is this small can a chunk reach the margin
        shown = torch.cat([
            hall.gaps(*pair)
            for pair in zip(state.split(8192), y.split(8192), strict=True)
        ])
        near = (shown.amin(-1) < NEAR_M).nonzero()[:, 0]
        near_train, near_val = near[~val[near]], near[val[near]]
        torch.cuda.empty_cache()
        logger.info("near the hall", windows=len(near), of=len(x))
    if args.own:
        own = np.load(args.own)
        own_x, own_state = (torch.from_numpy(own[k]).cuda() for k in ("x", "state"))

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

    def predict(net: nn.Module, seen: torch.Tensor, chunk: torch.Tensor, start: float):
        """The squared error of the flow at random times from `start` on, and the chunk it points to from there."""
        target = (chunk / scale).flatten(1)
        noise = torch.randn_like(target)
        t = start + (1 - start) * torch.rand(len(target), 1, device="cuda")
        at = (1 - t) * noise + t * target
        flow = net(
            torch.cat([((seen - mean) / std).flatten(1), at, time_features(t)], dim=-1)
        )
        end = (at + (1 - t) * flow).view_as(chunk) * scale
        return (flow - (target - noise)).square().mean(), end

    def too_close(net: nn.Module, rows: torch.Tensor) -> torch.Tensor:
        """How far, as a share of the margin, predicted chunks bring the truck closer to the hall than the margin, or than
        the demonstration where that is closer itself. Late on its way the flow points to one chunk, not a mean of several."""
        _, end = predict(net, x[rows], y[rows], LATE)
        goal = shown[rows].clamp(max=args.margin)
        return ((goal - hall.gaps(state[rows], end)).clamp_min(0) / args.margin).mean()

    def own_too_close() -> torch.Tensor:
        """The same where a policy drove: for a chunk this policy draws there, against the margin or the gap it has already."""
        rows = torch.randint(len(own_x), (NEAR_BATCH,), device="cuda")
        seen, steps = own_x[rows], 4
        with torch.no_grad():
            chunk = torch.randn(len(rows), actions, device="cuda")
            for k in range(steps):
                t = torch.full((len(rows), 1), k / steps, device="cuda")
                told = torch.cat(
                    [((seen - mean) / std).flatten(1), chunk, time_features(t)], dim=-1
                )
                chunk += averaged(told) / steps
            chunk = chunk.view(len(rows), *y.shape[1:]) * scale
        _, end = predict(model, seen, chunk, LATE)
        here = hall.clearance(own_state[rows, :3]).amin(-1, keepdim=True)
        goal = here.clamp(0, args.margin)
        return (
            (goal - hall.gaps(own_state[rows], end)).clamp_min(0) / args.margin
        ).mean()

    for step in range(1, args.steps + 1):
        batch = train_rows[torch.randint(len(train_rows), (args.batch,), device="cuda")]
        train_loss, _ = predict(model, x[batch], y[batch], 0.0)
        total = train_loss
        if args.penalty and step % EVERY == 0:
            some = near_train[
                torch.randint(len(near_train), (NEAR_BATCH,), device="cuda")
            ]
            close = too_close(model, some) + (own_too_close() if args.own else 0.0)
            total = total + EVERY * args.penalty * close
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        schedule.step()
        averaged.update_parameters(model)
        if step % (args.steps // 10) == 0:
            with torch.inference_mode():
                some = val_rows[torch.randint(len(val_rows), (16_384,), device="cuda")]
                log = {
                    "train": train_loss.item(),
                    "val": predict(averaged, x[some], y[some], 0.0)[0].item(),
                }
                if args.hall:
                    log["val_close"] = too_close(averaged, near_val).item()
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
        "train_windows": len(train_rows),
        "val": log,
        "wall_s": time.monotonic() - started,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
