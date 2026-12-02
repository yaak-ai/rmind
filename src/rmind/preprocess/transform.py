"""The training-side image transform, derived from `preprocess.spec` (no copy of the chain).

Training frames on disk are the spec's *prefix*: the image after `ops[:at]` as RGB8 (a lens frame
cache, or legacy frames made by another tool at that size). `LensTail` runs the rest, the *tail*
(`ops[at:]` + normalisation), on each batch: the same lens kernels and the same bytes as serving.

    image:
      _target_: rmind.preprocess.transform.LensTail
      spec: ${preprocess.spec}
      at: ${preprocess.cache.at}

Change the crop, the final size or the aspect in the spec and the tail changes with it; the frames on
disk stay valid as long as the prefix is unchanged (`python -m lens diff old.yaml new.yaml --cache-at
<at>` says "retrain only"). The prefix contract of a lens cache is asserted by
`assert_prefix_frames` when the datamodule opens the frame directory.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from rmind.preprocess import lens_package, plain_spec

__all__ = ["LensTail", "assert_prefix_frames"]


class LensTail(nn.Module):
    """`(..., H, W, 3)` uint8 frames (the spec's prefix) -> `(..., 3, h, w)` model input.

    Runs on the CPU with the lens reference kernels; CUDA inputs are processed on the CPU and moved
    back (bit-identical to the lens CUDA kernels; the tail is cheap at these sizes). No gradient.

    Raises:
        ValueError: If the frames are not the size of the spec's prefix.
    """

    def __init__(self, spec: Any, at: int | str = "geometry") -> None:
        super().__init__()
        lens = lens_package()
        self.spec = lens.validate(plain_spec(spec))
        self.split = lens.split(self.spec, at)
        self.plan = self.split.tail_plan()
        w, h = self.split.size
        self.in_hw = (int(h), int(w))
        self.out_shape = tuple(int(x) for x in self.plan.out_shape)

    @property
    def contract_sha256(self) -> str:
        return str(lens_package().contract_sha256(self.spec))

    def extra_repr(self) -> str:
        return (
            f"at={self.split.at}, in={self.in_hw[1]}x{self.in_hw[0]} rgb8, "
            f"out={self.out_shape}, tail={self.split.tail_contract_sha256[:16]}"
        )

    @torch.no_grad()
    def forward(self, frames: Tensor) -> Tensor:
        if tuple(frames.shape[-3:]) != (*self.in_hw, 3):
            message = (
                f"LensTail expects (..., {self.in_hw[0]}, {self.in_hw[1]}, 3) RGB8 frames "
                f"(the spec's prefix after {self.split.at} ops), got {tuple(frames.shape)}"
            )
            raise ValueError(message)
        lead = frames.shape[:-3]
        flat = frames.reshape(-1, *self.in_hw, 3).to("cpu", torch.uint8).numpy()
        out = self.plan.run_cpu(np.ascontiguousarray(flat))
        result = torch.from_numpy(out).reshape(*lead, *self.out_shape)
        return result.to(frames.device)


def assert_prefix_frames(directory: Path, spec: Any, at: int | str) -> Any:
    """Check that a frame directory holds the prefix of `spec` split at `at`.

    The directory must carry a lens prefix record (SPEC.json / SPEC.yaml, written by
    `lens.cache.write_prefix_record`, or a standard pre-norm cache). Returns the lens Split.

    A cache made with another prefix raises `lens.cache.CacheMismatch`.
    """
    lens = lens_package()
    found = lens.cache.assert_prefix_cache(
        Path(directory), lens.validate(plain_spec(spec))
    )
    wanted = lens.split(lens.validate(plain_spec(spec)), at)
    if found.at != wanted.at:
        message = (
            f"{directory}: cache holds the prefix after {found.at} ops, the config says "
            f"preprocess.cache.at={wanted.at}"
        )
        raise lens.cache.CacheMismatch(message)
    return found
