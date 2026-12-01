"""D12 frame sources: the legacy JPEGs and the truck-chain (kit) PNGs.

Both are 256x144 8-bit RGB, HWC, indexed by the 0-based encoded frame of the
camera's video, and live side by side under `{job}/{camera}/frames/`:

    256x144/{frame_idx:06d}.jpg       ffmpeg scale_cuda + JPEG q16 (legacy)
    256x144_kit/{frame_idx:06d}.png   coppernic cu-infer kernels, lossless

The kit PNGs hold exactly what the truck feeds the engine: its preprocessing
writes `u8 / 255` as FP32, which is what `ToDtype(scale=True)` makes of these
bytes in the model's input transform. The training config picks one through the
`d12_frames` config group (`d12_frames=jpeg` or `d12_frames=kit_png`).

Lens contract (yaak-ai/lens): the kit PNGs are the pre-normalisation image of the
frozen lens templates `d12_v1` (1920x1080 videos) and `d12_v1_720p` (1280x720),
whose `contract_sha256` digests `d12_frames.lens` carries. The dataloader refuses a
frame directory made with another contract (`frame_source`), and training writes
the contract into every checkpoint (`LensContractCallback`), from where the export
puts it into the manifest for serving to assert. The legacy JPEGs have no contract
(`d12_frames.lens: null`) and are not checked.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt
import pytorch_lightning as pl
import simplejpeg
import torch
from omegaconf import DictConfig, OmegaConf
from rbyte.streams.path import PathSource
from torchvision.io import decode_png

FrameFormat = Literal["jpeg", "kit_png"]

FRAME_FORMATS: Final[dict[str, tuple[str, str]]] = {
    "jpeg": ("256x144", "jpg"),
    "kit_png": ("256x144_kit", "png"),
}


def decode_png_rgb(data: bytes) -> npt.NDArray[np.uint8]:
    """Decode an 8-bit RGB PNG to an HWC uint8 array.

    torchvision's libpng decoder measured ~0.6 ms per 256x144 frame on one CPU
    thread against ~0.8 ms for PIL.

    Raises:
        ValueError: If the PNG is not 3-channel RGB.
    """
    image = decode_png(torch.frombuffer(bytearray(data), dtype=torch.uint8))
    if image.shape[0] != 3:  # ruff: ignore[magic-value-comparison]
        message = f"expected an RGB PNG, got {image.shape[0]} channels"
        raise ValueError(message)
    return image.permute(1, 2, 0).contiguous().numpy()


def decode_jpeg_rgb(data: bytes) -> npt.NDArray[np.uint8]:
    """Decode a legacy frame exactly as the `jpeg` training config does."""
    return simplejpeg.decode_jpeg(
        data, colorspace="rgb", fastdct=True, fastupsample=True
    )


def frame_path(job: Path, camera: str, index: int, frames: FrameFormat) -> Path:
    directory, extension = FRAME_FORMATS[frames]
    return job / camera / "frames" / directory / f"{index:06d}.{extension}"


def read_frame(
    job: Path, camera: str, index: int, frames: FrameFormat
) -> npt.NDArray[np.uint8]:
    data = frame_path(job, camera, index, frames).read_bytes()
    return decode_png_rgb(data) if frames == "kit_png" else decode_jpeg_rgb(data)


SPEC_JSON: Final = "SPEC.json"
# Frame caches made before lens wrote SPEC.json files, accepted by directory name.
# lens verified `256x144_kit` byte-identical (pixels and PNG bytes) to d12_v1 /
# d12_v1_720p on every D12 job (lens tools/check_kit_cache.py).
KNOWN_CACHES: Final[dict[str, frozenset[str]]] = {
    "256x144_kit": frozenset({"d12_v1", "d12_v1_720p"})
}


class LensContractError(RuntimeError):
    """Frames or a checkpoint were made with a different lens contract."""


def _plain(lens: Any) -> dict[str, Any] | None:
    if lens is None:
        return None
    if isinstance(lens, DictConfig):
        lens = OmegaConf.to_container(lens, resolve=True)
    if not isinstance(lens, Mapping):
        message = f"d12_frames.lens must be a mapping or null, got {type(lens)}"
        raise TypeError(message)
    return {str(k): v for k, v in lens.items()}


def contracts(lens: Any) -> dict[str, str]:
    """Template name -> contract_sha256 from a `d12_frames.lens` node."""
    node = _plain(lens) or {}
    return {str(k): str(v).lower() for k, v in node.get("contract_sha256", {}).items()}


def assert_frames_contract(frames_dir: Path, lens: Any) -> str:
    """Check that a frame directory was made with a configured lens contract.

    A lens cache (`frames/<contract_sha256[:16]>/`) carries SPEC.json, whose
    `contract_sha256` must be one of `lens.contract_sha256`. A known pre-lens cache
    (`KNOWN_CACHES`) is accepted when one of its templates is configured.

    Returns:
        The matched contract_sha256 (or the known cache's name).

    Raises:
        LensContractError: If the frames were made with another contract.
    """
    expected = contracts(lens)
    if not expected:
        message = "d12_frames.lens has no contract_sha256 entries"
        raise LensContractError(message)
    spec_json = frames_dir / SPEC_JSON
    if spec_json.is_file():
        got = str(json.loads(spec_json.read_text()).get("contract_sha256", "")).lower()
        if got not in expected.values():
            message = (
                f"{frames_dir}: frames have lens contract {got[:16]}, the config "
                f"expects {sorted(v[:16] for v in expected.values())}"
            )
            raise LensContractError(message)
        return got
    templates = KNOWN_CACHES.get(frames_dir.name)
    if templates is not None and templates & expected.keys():
        return frames_dir.name
    message = (
        f"{frames_dir}: no {SPEC_JSON} and not a known lens cache "
        f"({sorted(KNOWN_CACHES)}); cannot check its lens contract"
    )
    raise LensContractError(message)


def frame_source(
    *, path: str, decoder: Callable[[bytes], npt.ArrayLike], lens: Any = None
) -> PathSource:
    """rbyte PathSource over `{frames_dir}/{:06d}.<ext>`, after the lens check."""
    if lens is not None:
        assert_frames_contract(Path(path).parent, lens)
    return PathSource(path=Path(path), decoder=decoder)


class LensContractCallback(pl.Callback):
    """Store the frames' lens contract in each checkpoint; refuse to resume from a
    checkpoint trained on another contract (cache == checkpoint)."""

    KEY: Final = "lens"

    def __init__(self, lens: Any = None) -> None:
        super().__init__()
        self.lens = _plain(lens)

    def on_save_checkpoint(
        self,
        trainer: pl.Trainer,  # ruff: ignore[unused-method-argument]
        pl_module: pl.LightningModule,  # ruff: ignore[unused-method-argument]
        checkpoint: dict[str, Any],
    ) -> None:
        checkpoint[self.KEY] = self.lens

    def on_load_checkpoint(
        self,
        trainer: pl.Trainer,  # ruff: ignore[unused-method-argument]
        pl_module: pl.LightningModule,  # ruff: ignore[unused-method-argument]
        checkpoint: dict[str, Any],
    ) -> None:
        if self.KEY not in checkpoint:
            return  # checkpoints from before the contract was recorded
        saved = contracts(checkpoint[self.KEY])
        if set(saved.values()) != set(contracts(self.lens).values()):
            message = (
                f"checkpoint lens contract {sorted(saved)} differs from the "
                f"configured frames' {sorted(contracts(self.lens))}"
            )
            raise LensContractError(message)
