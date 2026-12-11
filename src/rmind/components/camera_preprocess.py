"""Camera preprocessing as one exportable PyTorch module.

The same module makes the training frames (run on decoded video, written as a
lossless u8 cache) and runs inside the serving engine (exported with the policy
into one ONNX graph, then TensorRT). There is no separate spec or runtime: the
engine carries the computation, and the Hydra node that built the module is
recorded beside it for provenance.

Input is one camera frame as NV12 (`[B, H * 3 / 2, W]` uint8: the Y plane, then
interleaved U/V at half resolution in both axes), the format a hardware video
decoder emits. Output is RGB NCHW float on the u8 grid (integers 0..255), i.e.
exactly the bytes of the cache image; the model's own input transform scales it.

Every op reproduces the truck's legacy kernels (coppernic cu-infer
`nvmm_preprocess.cu`) in their op order, so the chain `d12_v1` gives the same
bytes as the kit-chain training frames. Two rules keep it exportable and exact:

- TensorRT has no uint8 intermediates, so the input is cast to float first and
  every op works on float values on the u8 grid.
- Rounding to u8 happens where the legacy kernels round (`RoundU8`), so float
  graphs and u8 caches agree bit for bit. These ops must run in fp32: serving
  builds pin every layer under the `preprocess` scope to fp32.
"""

import ast
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import Tensor, nn

CONFIGS: Final = Path(__file__).resolve().parents[3] / "config" / "camera_preprocess"

# BT.709 limited range -> RGB, the legacy kernel's fp32 constants and op order
_Y_SCALE: Final = float(np.float32(1.16438356))
_R_V: Final = float(np.float32(1.79274107))
_G_U: Final = float(np.float32(-0.21324861))
_G_V: Final = float(np.float32(-0.53290933))
_B_U: Final = float(np.float32(2.11240179))
_PILLOW_BITS: Final = 22


class Nv12ToRgb(nn.Module):
    """NV12 uint8 `[B, H * 3 / 2, W]` -> RGB `[B, 3, H, W]` on the u8 grid.

    BT.709 limited range, chroma nearest (each U/V sample covers 2x2 pixels),
    round half to even, clamp to 0..255: the legacy kernel's arithmetic.
    """

    def forward(self, nv12: Tensor) -> Tensor:  # ruff: ignore[no-self-use]
        batch, rows, width = nv12.shape
        height = rows * 2 // 3
        frame = nv12.float()  # cast first: TensorRT has no uint8 intermediates
        luma = frame[:, :height]
        chroma = frame[:, height:].reshape(batch, height // 2, width // 2, 2)
        u = _upsample2(chroma[..., 0], batch, height, width)
        v = _upsample2(chroma[..., 1], batch, height, width)
        return _yuv_to_rgb(luma, u, v)

    @staticmethod
    def sampled(nv12: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
        """The same conversion for the pixels at `rows` x `columns` only: the
        conversion is per pixel, so this equals `forward(nv12)[..., rows, :][...,
        columns]` exactly, at a fraction of the cost when a resize reads few pixels."""
        height = nv12.shape[1] * 2 // 3
        luma = nv12[:, rows][:, :, columns].float()
        chroma = nv12[:, height + rows // 2]
        u = chroma[:, :, (columns // 2) * 2].float()
        v = chroma[:, :, (columns // 2) * 2 + 1].float()
        return _yuv_to_rgb(luma, u, v)


def _yuv_to_rgb(luma: Tensor, u: Tensor, v: Tensor) -> Tensor:
    u, v = u - 128.0, v - 128.0
    c = (luma - 16.0) * _Y_SCALE
    rgb = torch.stack(
        [_fma(v, _R_V, c), _fma(v, _G_V, _fma(u, _G_U, c)), _fma(u, _B_U, c)], dim=1
    )
    return torch.round(rgb).clamp(0.0, 255.0)


def _upsample2(plane: Tensor, batch: int, height: int, width: int) -> Tensor:
    half_h, half_w = height // 2, width // 2
    return (
        plane[:, :, None, :, None]
        .expand(batch, half_h, 2, half_w, 2)
        .reshape(batch, height, width)
    )


def _legacy_axis(
    size_in: int, size_out: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """Half-pixel source coordinate of each output pixel as the legacy kernel
    computes it in fp32 (`(o + 0.5) * in * (1 / out) - 0.5`, one rounding for the
    multiply-add), split into clamped taps `i0`, `i1` and the weight `d`."""
    o = np.arange(size_out, dtype=np.float32)
    a = ((o + np.float32(0.5)) * np.float32(size_in)).astype(np.float32)
    r = np.float32(1.0) / np.float32(size_out)
    x = (a.astype(np.float64) * np.float64(r) - 0.5).astype(np.float32)
    x0 = np.floor(x)
    d = (x - x0).astype(np.float32)
    i0 = x0.astype(np.int64)
    return np.clip(i0, 0, size_in - 1), np.clip(i0 + 1, 0, size_in - 1), d


class ResizeBilinear(nn.Module):
    """Bilinear resize without antialiasing, as the legacy kernel computes it:
    half-pixel centres, 4 taps clamped to the image, lerp in x then in y
    (`p0 + d * (p1 - p0)`). Output is float; follow it with `RoundU8`.

    Args:
        size: Output `[width, height]`.
    """

    def __init__(self, size: Sequence[int]) -> None:
        super().__init__()
        self.width, self.height = int(size[0]), int(size[1])

    def forward(self, x: Tensor) -> Tensor:
        x0, x1, dx = _taps(x.shape[-1], self.width, x.device)
        y0, y1, dy = _taps(x.shape[-2], self.height, x.device)
        return _bilinear(x, x0, x1, dx, y0, y1, dy)

    def from_nv12(self, nv12: Tensor) -> Tensor:
        """`forward(Nv12ToRgb()(nv12))`, converting only the pixels it reads."""
        height, width = nv12.shape[1] * 2 // 3, nv12.shape[2]
        x0, x1, dx = _taps(width, self.width, nv12.device)
        y0, y1, dy = _taps(height, self.height, nv12.device)
        rows, (y0, y1) = _compact(y0, y1)
        columns, (x0, x1) = _compact(x0, x1)
        x = Nv12ToRgb.sampled(nv12, rows, columns)
        return _bilinear(x, x0, x1, dx, y0, y1, dy)


def _taps(
    size_in: int, size_out: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    i0, i1, d = _legacy_axis(size_in, size_out)
    return (
        torch.from_numpy(i0).to(device),
        torch.from_numpy(i1).to(device),
        torch.from_numpy(d).to(device),
    )


def _compact(*taps: Tensor) -> tuple[Tensor, list[Tensor]]:
    used = torch.unique(torch.cat(taps))
    return used, [torch.searchsorted(used, tap) for tap in taps]


def _bilinear(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    x: Tensor, x0: Tensor, x1: Tensor, dx: Tensor, y0: Tensor, y1: Tensor, dy: Tensor
) -> Tensor:
    r0, r1 = x[..., y0, :], x[..., y1, :]
    top = _lerp(dx, r0[..., x0], r0[..., x1])
    bottom = _lerp(dx, r1[..., x0], r1[..., x1])
    return _lerp(dy[:, None], top, bottom)


def _lerp(d: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """`a + d * (b - a)`, one rounding (see `_fma`)."""
    return _fma(d, b - a, a)


def _fma(a: Tensor, b: Tensor | float, c: Tensor) -> Tensor:
    """`a * b + c` rounded once to fp32, like the legacy kernels' fused multiply-adds.

    In the exported graph this is the plain fp32 expression, which TensorRT
    contracts into the same FMA. Eager PyTorch does not contract, so it computes
    in float64, where the product and sum of these operands (pixel values, fp32
    weights and colour coefficients) are exact, and rounds to fp32 once.
    """
    if torch.onnx.is_in_onnx_export():
        return a * b + c
    b = b.double() if isinstance(b, Tensor) else b
    return (a.double() * b + c.double()).float()


class RoundU8(nn.Module):
    """Round half to even and clamp to 0..255 (kept as float)."""

    def forward(self, x: Tensor) -> Tensor:  # ruff: ignore[no-self-use]
        return torch.round(x).clamp(0.0, 255.0)


def pillow_coefficients(
    size_in: int, size_out: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Pillow's antialiased bilinear filter (`ImagingResample`, support 1, 8-bit
    fixed point): tap indices `[out, K]` and integer weights `[out, K]` scaled by
    2^22. Padded taps have weight 0."""
    scale = size_in / size_out
    filter_scale = max(scale, 1.0)
    support = filter_scale
    taps = math.ceil(support) * 2 + 1
    index = np.zeros((size_out, taps), np.int64)
    weight = np.zeros((size_out, taps), np.int64)
    for out in range(size_out):
        center = (out + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        count = min(int(center + support + 0.5), size_in) - lo
        k = np.zeros(taps)
        for t in range(count):
            distance = abs((t + lo - center + 0.5) / filter_scale)
            k[t] = 1.0 - distance if distance < 1.0 else 0.0
        total = k[:count].sum()
        if total > 0.0:
            k[:count] /= total
        q = np.where(
            k < 0,
            np.trunc(-0.5 + k * (1 << _PILLOW_BITS)),
            np.trunc(0.5 + k * (1 << _PILLOW_BITS)),
        )
        index[out, :count] = np.arange(lo, lo + count)
        index[out, count:] = lo
        weight[out] = q.astype(np.int64)
    return index, weight


class ResizeAntialiased(nn.Module):
    """Pillow's antialiased bilinear resize, bit-exact in fp32: horizontal pass,
    round to u8, vertical pass, round to u8 (Pillow's 8-bit path).

    Written as banded taps (Gather + Mul + ReduceSum) because TensorRT rejects
    ONNX Resize with antialiasing. Each 22-bit weight is split into two 11-bit
    halves so that every partial sum is an integer below 2^24 and exact in fp32;
    in fp16 these sums overflow, which is why preprocessing is pinned to fp32.

    Args:
        size: Output `[width, height]`.
    """

    def __init__(self, size: Sequence[int]) -> None:
        super().__init__()
        self.width, self.height = int(size[0]), int(size[1])

    def forward(self, x: Tensor) -> Tensor:
        index, high, low = _pillow_taps(x.shape[-1], self.width, x.device)
        x = _fixed_point(x[..., index], high, low, -1)
        index, high, low = _pillow_taps(x.shape[-2], self.height, x.device)
        return _fixed_point(x[..., index, :], high[..., None], low[..., None], -2)


def _pillow_taps(
    size_in: int, size_out: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    index, weight = pillow_coefficients(size_in, size_out)
    return (
        torch.from_numpy(index).to(device),
        torch.from_numpy((weight >> 11).astype(np.float32)).to(device),
        torch.from_numpy((weight & 2047).astype(np.float32)).to(device),
    )


def _fixed_point(taps: Tensor, high: Tensor, low: Tensor, dim: int) -> Tensor:
    """Pillow's `clip((sum(px * w) + 2^21) >> 22)` exactly in fp32, with
    `w = high * 2^11 + low`."""
    upper = (taps * high).sum(dim)
    carry = torch.floor(((taps * low).sum(dim) + 2097152.0) * (1.0 / 2048.0))
    return torch.floor((upper + carry) * (1.0 / 2048.0)).clamp(0.0, 255.0)


class CameraPreprocess(nn.Sequential):
    """A preprocessing chain: NV12 uint8 in, RGB NCHW float on the u8 grid out.

    Built from the Hydra config group `camera_preprocess` (one list of ops). The
    first op must take NV12 (`Nv12ToRgb`) and the last must round (`RoundU8` or
    `ResizeAntialiased`), so the output is the cache image exactly.

    Args:
        ops: The ops in order.
        name: The chain's name, recorded with caches and exports.
    """

    def __init__(self, ops: Sequence[nn.Module], name: str) -> None:
        super().__init__(*ops)
        self.name = name

    def forward(self, input: Tensor) -> Tensor:
        """NV12 uint8 `[B, H * 3 / 2, W]` -> RGB `[B, 3, h, w]` on the u8 grid."""
        ops = list(self)
        x = input
        # eager only (cache jobs): convert colour just for the pixels the first
        # resize reads; the exported graph keeps the plain op order
        if (
            not torch.onnx.is_in_onnx_export()
            and len(ops) > 1
            and isinstance(ops[0], Nv12ToRgb)
            and isinstance(ops[1], ResizeBilinear)
        ):
            x, ops = ops[1].from_nv12(input), ops[2:]
        for op in ops:
            x = op(x)
        return x

    def to_u8(self, nv12: Tensor) -> Tensor:
        """The cache image: NV12 `[B, H * 3 / 2, W]` -> RGB `[B, H, W, 3]` uint8."""
        return self(nv12).permute(0, 2, 3, 1).to(torch.uint8)


def load_preprocess(name: str) -> tuple[CameraPreprocess, dict[str, Any]]:
    """The `camera_preprocess` config `name` (or a YAML file), built in eval mode,
    and its resolved node (recorded with caches and exports).

    Raises:
        TypeError: If the config does not build a `CameraPreprocess`.
    """
    path = Path(name)
    if not path.is_file():
        path = CONFIGS / f"{name}.yaml"
    node = OmegaConf.load(path).camera_preprocess
    module = instantiate(node).eval()
    if not isinstance(module, CameraPreprocess):
        message = f"{path} does not build a CameraPreprocess"
        raise TypeError(message)
    resolved = cast("dict[str, Any]", OmegaConf.to_container(node, resolve=True))
    return module, resolved


SCOPE: Final = "preprocess"
NV12_INPUT: Final = "nv12"


class CameraInput(nn.Module):
    """A policy's camera input inside the serving graph: NV12 uint8 in, the unit
    RGB tensor the policy was trained on out (`[B, 1, 3, H, W]`, `u8 / 255`, as
    the export's training-side reference computes it).

    Every layer it adds to an ONNX graph sits under the `preprocess` scope
    (`scope_onnx_nodes`), which serving builds pin to fp32.
    """

    def __init__(self, preprocess: CameraPreprocess) -> None:
        super().__init__()
        self.preprocess = preprocess

    def forward(self, nv12: Tensor) -> Tensor:
        return self.preprocess(nv12)[:, None] / 255


def scope_onnx_nodes(model: Any) -> int:  # onnx.ModelProto
    """Prefix the name of every node exported from a `preprocess` module with
    `preprocess/`, so TensorRT layer names carry the scope (fp32 pinning and the
    engine check match on it). Uses the dynamo exporter's name-scope metadata.

    Returns:
        The number of renamed nodes.
    """
    renamed = 0
    for node in model.graph.node:
        scopes = next(
            (p.value for p in node.metadata_props if p.key == _NAME_SCOPES), None
        )
        if scopes is None:
            continue
        parts = ast.literal_eval(scopes)
        if any(part == SCOPE or part.endswith(f".{SCOPE}") for part in parts):
            node.name = f"{SCOPE}/{node.name}"
            renamed += 1
    return renamed


_NAME_SCOPES: Final = "pkg.torch.onnx.name_scopes"
_REDUCED_PRECISION: Final = re.compile(
    r"\b(Half|FP16|BFloat16|BF16|FP8|FP4|Int8|INT8)\b"
)


def precision_violations(engine_information: Mapping[str, Any]) -> list[str]:
    """Engine layers under the `preprocess` scope that read or write anything
    but fp32 / integer tensors, from the TensorRT engine inspector's JSON
    (`LayerInformationFormat.JSON`, detailed profiling verbosity).

    The preprocessing graph holds integers up to 2^23 and pixel coordinates up to
    1920: fp16 turns it into garbage (255 LSB) and bf16 / int8 are worse, so a
    serving engine must have no such layer. A fused layer that mixes preprocessing
    with model layers counts as preprocessing.

    Raises:
        ValueError: If the inspector JSON has no per-layer formats (built
            without detailed profiling verbosity) or no preprocessing layer.
    """
    layers = [
        layer
        for layer in engine_information.get("Layers", [])
        if isinstance(layer, dict)
    ]
    if not layers:
        message = "engine inspector has no layer details (build with detailed profiling verbosity)"
        raise ValueError(message)
    # TensorRT 10 keeps ONNX node names as layer names; TensorRT 11 (Myelin) names
    # its kernels itself and lists the ONNX nodes in `Metadata`
    scoped = [
        layer
        for layer in layers
        if f"{SCOPE}/" in str(layer.get("Name", "")) + str(layer.get("Metadata", ""))
    ]
    if not scoped:
        message = f"no engine layer carries the {SCOPE!r} scope"
        raise ValueError(message)
    violations = []
    for layer in scoped:
        formats = [
            str(tensor.get("Format/Datatype", tensor.get("Datatype", "")))
            for tensor in (*layer.get("Inputs", []), *layer.get("Outputs", []))
        ]
        if any(_REDUCED_PRECISION.search(text) for text in formats):
            violations.append(f"{str(layer.get('Name'))[:120]}: {formats}")
    return violations
