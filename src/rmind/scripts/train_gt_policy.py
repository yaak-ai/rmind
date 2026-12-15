"""Train the ML-1023 ground-truth policy: an MLP from the simulator's true state to the 30 Hz action chunk.

A diagnostic without vision: it separates control and supervision problems from perception. The windows come from cradle's
studies/ml1023_sim_pick_drop/gt/prepare.py, and cradle's fast/policies/gt.py runs the result in NumPy.

    uv run --extra train python -m rmind.scripts.train_gt_policy --windows windows.npz --out <dir>/<name>
"""

import argparse
import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from structlog import get_logger
from torch import nn

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--val-share", type=float, default=0.1, help="of the episodes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def main() -> None:
    args, started = parse_args(), time.monotonic()
    torch.manual_seed(args.seed)
    data = np.load(args.windows)
    x, y, episode = (
        torch.from_numpy(data[k]).to(args.device) for k in ("x", "y", "episode")
    )
    episodes = int(episode.max()) + 1
    held_out = torch.randperm(episodes, device=args.device)[
        : round(args.val_share * episodes)
    ]
    val = torch.isin(episode, held_out)
    train_x, train_y, val_x, val_y = x[~val], y[~val], x[val], y[val]
    mean, std = train_x.mean((0, 1)), train_x.std((0, 1)).clamp_min(1e-3)

    sizes = [x[0].numel(), *[args.width] * args.depth]
    model = nn.Sequential(
        *(
            m
            for a, b in itertools.pairwise(sizes)
            for m in (nn.Linear(a, b), nn.ReLU())
        ),
        nn.Linear(args.width, y[0].numel()),
    ).to(args.device)
    averaged = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.steps, pct_start=0.05
    )

    def loss(
        net: nn.Module, inputs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """The L1 error per action: a median, so it does not average a lift with the stop before it."""
        return (
            (net(((inputs - mean) / std).flatten(1)).view_as(actions) - actions)
            .abs()
            .mean((0, 1))
        )

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    )
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()} | {
        "encoding": str(data["encoding"]),
        "datasets": data["datasets"].tolist(),
        "git": {"rmind": git.stdout.strip()},
        "train_windows": len(train_x),
        "val_windows": len(val_x),
        "episodes": episodes,
    }
    run = None
    if not args.no_wandb:
        import wandb  # ruff: ignore[import-outside-top-level]

        run = wandb.init(
            entity="yaak",
            project="rmind-palleter",
            group="ml1023-fast",
            name=args.out.name,
            config=meta,
        )

    names = ("traction", "steering", "fork1")
    for step in range(1, args.steps + 1):
        batch = torch.randint(len(train_x), (args.batch,), device=args.device)
        train_loss = loss(model, train_x[batch], train_y[batch])
        optimizer.zero_grad()
        train_loss.sum().backward()
        optimizer.step()
        schedule.step()
        averaged.update_parameters(model)
        if step % (args.steps // 10) == 0:
            with torch.inference_mode():
                val_loss = loss(averaged, val_x, val_y)
            log = {
                f"{split}/{n}_l1": v.item()
                for split, vs in (("train", train_loss), ("val", val_loss))
                for n, v in zip(names, vs, strict=True)
            }
            logger.info("step", step=step, s=round(time.monotonic() - started), **log)
            if run:
                run.log(log, step=step)

    layers = [m for m in averaged.module if isinstance(m, nn.Linear)]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "policy.npz",
        encoding=meta["encoding"],
        step=args.steps,
        history=x.shape[1],
        layers=len(layers),
        mean=mean.cpu().numpy(),
        std=std.cpu().numpy(),
        **{
            f"{k}{i}": getattr(m, k).detach().cpu().numpy()
            for i, m in enumerate(layers)
            for k in ("weight", "bias")
        },
    )
    meta |= {"val": log, "wall_s": time.monotonic() - started}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    if run:
        run.finish()


if __name__ == "__main__":
    main()
