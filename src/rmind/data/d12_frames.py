"""D12 frame sources: the legacy JPEGs and the truck-chain (kit) PNGs.

Both are 256x144 8-bit RGB, HWC, indexed by the 0-based encoded frame of the
camera's video, and live side by side under `{job}/{camera}/frames/`:

    256x144/{frame_idx:06d}.jpg       ffmpeg scale_cuda + JPEG q16 (legacy)
    256x144_kit/{frame_idx:06d}.png   coppernic cu-infer kernels, lossless

The kit PNGs hold exactly what the truck feeds the engine: its preprocessing
writes `u8 / 255` as FP32, which is what `ToDtype(scale=True)` makes of these
bytes in the model's input transform. The training config picks one through the
`d12_frames` config group (`d12_frames=jpeg` or `d12_frames=kit_png`).
"""

from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import simplejpeg
import torch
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
