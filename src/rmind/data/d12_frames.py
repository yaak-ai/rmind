"""D12 frame sources: the legacy JPEGs and the truck-chain (kit) PNGs.

Both are 256x144 8-bit RGB, HWC, indexed by the 0-based encoded frame of the
camera's video, and live side by side under `{job}/{camera}/frames/`:

    256x144/{frame_idx:06d}.jpg       ffmpeg scale_cuda + JPEG q16 (legacy)
    256x144_kit/{frame_idx:06d}.png   coppernic cu-infer kernels, lossless
    256x144_kit_full/{frame_idx:06d}.png   same geometry, BT.709 full-range colour

The kit PNGs hold exactly what the truck feeds the engine: its preprocessing
writes `u8 / 255` as FP32, which is what `ToDtype(scale=True)` makes of these
bytes in the model's input transform. The training config picks one through the
`d12_frames` config group (`d12_frames=jpeg`, `kit_png` or `kit_png_full`).

Lens contract (yaak-ai/lens): the kit PNGs are the pre-normalisation image of the
frozen lens templates `d12_v1` (1920x1080 videos) and `d12_v1_720p` (1280x720),
whose `contract_sha256` digests `d12_frames.lens` carries. The dataloader refuses a
frame directory made with another contract (`frame_source`), and training writes
the contracts into every checkpoint (`LensContractCallback`, `ckpt["lens_frames"]`), from
where the export puts them into the manifest for serving to assert. The model's lens bundle
(`rmind.preprocess.bundle`, `ckpt["lens"]`) records the serving spec next to them. The legacy JPEGs have no contract
(`d12_frames.lens: null`) and are not checked.

`kit_png_full` (templates `d12_v1_full` / `d12_v1_720p_full`: the same geometry
with BT.709 full-range colour) leaves its digests null in the config until they are
pinned; `resolve_lens` fills them before training, from the lens package or from the
cache's own SPEC.json.
"""

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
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

FrameFormat = Literal["jpeg", "kit_png", "kit_png_full"]

FRAME_FORMATS: Final[dict[str, tuple[str, str]]] = {
    "jpeg": ("256x144", "jpg"),
    "kit_png": ("256x144_kit", "png"),
    "kit_png_full": ("256x144_kit_full", "png"),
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
    if FRAME_FORMATS[frames][1] == "png":
        return decode_png_rgb(data)
    return decode_jpeg_rgb(data)


SPEC_JSON: Final = "SPEC.json"
# Frame caches made before lens wrote SPEC.json files, accepted by directory name.
# lens verified `256x144_kit` byte-identical (pixels and PNG bytes) to d12_v1 /
# d12_v1_720p on every D12 job (lens tools/check_kit_cache.py). The source of truth
# is `lens.cache.KNOWN_CACHES`; this copy (used when lens, a private package, is not
# installed) is checked against it by tests/test_d12_frames.py when it is.
KNOWN_CACHES: Final[dict[str, frozenset[str]]] = {
    "256x144_kit": frozenset({"d12_v1", "d12_v1_720p"})
}
# Input (video) size of each frozen template: a known cache spans several templates,
# so a job's video size picks the one its frames were made with. Checked against
# `lens.legacy_spec(name)["input"]["size"]` by the tests when lens is installed.
TEMPLATE_INPUT_SIZE: Final[dict[str, tuple[int, int]]] = {
    "d12_v1": (1920, 1080),
    "d12_v1_720p": (1280, 720),
    "d12_v1_full": (1920, 1080),
    "d12_v1_720p_full": (1280, 720),
}


def known_caches() -> dict[str, frozenset[str]]:
    """`lens.cache.KNOWN_CACHES` when lens is installed, else this module's copy."""
    try:
        from lens.cache import (  # ruff: ignore[import-outside-top-level]
            KNOWN_CACHES as LENS_KNOWN,
        )
    except ImportError:
        return dict(KNOWN_CACHES)
    return {name: frozenset(entry["templates"]) for name, entry in LENS_KNOWN.items()}


def video_size(camera_dir: Path) -> tuple[int, int] | None:
    """(width, height) from the header of `frame_info_<camera>.txt`, if present."""
    info = camera_dir / f"frame_info_{camera_dir.name}.txt"
    if not info.is_file():
        return None
    with info.open() as handle:
        width, height, *_ = handle.readline().strip().split(",")
    return int(width), int(height)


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
    """Template name -> contract_sha256 from a `d12_frames.lens` node (templates
    whose digest is still null, see `resolve_lens`, are left out)."""
    node = _plain(lens) or {}
    table = node.get("contract_sha256") or {}
    return {str(k): str(v).lower() for k, v in table.items() if v is not None}


def unresolved(lens: Any) -> list[str]:
    """Templates of a `d12_frames.lens` node whose contract_sha256 is still null."""
    node = _plain(lens) or {}
    return sorted(
        str(k) for k, v in (node.get("contract_sha256") or {}).items() if v is None
    )


def _digest_from_lens(template: str) -> str | None:
    """contract_sha256 of a frozen template from the installed lens, if it has it."""
    try:
        import lens as lens_package  # ruff: ignore[import-outside-top-level]  # private
    except ImportError:
        return None
    try:
        spec = lens_package.legacy_spec(template)
    except lens_package.SpecError:
        return None
    return str(lens_package.contract_sha256(spec)).lower()


def _digest_from_spec_json(record: dict[str, Any], origin: Path) -> str:
    """The contract_sha256 a cache's SPEC.json claims, after checking that its
    contract hashes to it (needs lens: its canonical JSON is the hash input).

    Raises:
        LensContractError: If lens is missing or the contract does not hash to
            the claimed digest.
    """
    try:
        from lens import canonical  # ruff: ignore[import-outside-top-level]  # private
    except ImportError as error:
        message = (
            f"{origin}: checking a SPEC.json digest needs the lens package; install it "
            "or pin d12_frames.lens.contract_sha256 in the config"
        )
        raise LensContractError(message) from error
    claimed = str(record.get("contract_sha256", "")).lower()
    if hashlib.sha256(canonical(record.get("contract"))).hexdigest() != claimed:
        message = f"{origin}: contract does not hash to its contract_sha256"
        raise LensContractError(message)
    return claimed


def resolve_lens(lens: Any, frames_dirs: Iterable[Path]) -> dict[str, Any] | None:
    """Fill the null contract_sha256 entries of a `d12_frames.lens` node.

    Per template, in order: the installed lens package (`legacy_spec(template)`),
    else the first SPEC.json among `frames_dirs` whose spec names that template
    (`spec.legacy`), takes that template's video size, and whose contract hashes to
    its contract_sha256. Entries that are already set are never changed, and
    templates nothing resolves stay null (`unresolved`); `frame_source` then still
    refuses frames it cannot match to a digest.

    Raises:
        LensContractError: If a SPEC.json naming a missing template has the wrong
            input size or a contract that does not hash to its digest.
    """
    node = _plain(lens)
    if node is None or not unresolved(node):
        return node
    table = dict(node.get("contract_sha256") or {})
    for template in unresolved(node):
        table[template] = _digest_from_lens(template)
    for frames_dir in frames_dirs:
        missing = {t for t, v in table.items() if v is None}
        if not missing:
            break
        spec_json = frames_dir / SPEC_JSON
        if not spec_json.is_file():
            continue
        record = json.loads(spec_json.read_text())
        spec = record.get("spec") or record.get("contract") or {}
        template = spec.get("legacy")
        if template not in missing:
            continue
        size = spec.get("input", {}).get("size")
        if size is not None and tuple(size) != TEMPLATE_INPUT_SIZE.get(template):
            message = (
                f"{spec_json}: template {template} with input size {tuple(size)}, "
                f"expected {TEMPLATE_INPUT_SIZE.get(template)}"
            )
            raise LensContractError(message)
        table[template] = _digest_from_spec_json(record, spec_json)
    return {**node, "contract_sha256": table}


def assert_frames_contract(
    frames_dir: Path, lens: Any, input_size: tuple[int, int] | None = None
) -> str:
    """Check that a frame directory was made with a configured lens contract.

    A lens cache (`frames/<contract_sha256[:16]>/`) carries SPEC.json, whose
    `contract_sha256` must be one of `lens.contract_sha256`. A known pre-lens cache
    (`KNOWN_CACHES`) is accepted when one of its templates is configured.

    `input_size` (the job's video `(width, height)`, from frame_info) must equal the
    input size of the contract that matched: a 720p job read through a 1080p contract
    (or the reverse) is refused, including inside a known cache that spans both.

    Returns:
        The matched contract_sha256 (or `<known cache>:<template>`).

    Raises:
        LensContractError: If the frames were made with another contract.
    """
    expected = contracts(lens)
    if not expected:
        message = "d12_frames.lens has no contract_sha256 entries" + (
            f" (unresolved: {unresolved(lens)})" if unresolved(lens) else ""
        )
        raise LensContractError(message)
    spec_json = frames_dir / SPEC_JSON
    if spec_json.is_file():
        record = json.loads(spec_json.read_text())
        got = str(record.get("contract_sha256", "")).lower()
        if got not in expected.values():
            message = (
                f"{frames_dir}: frames have lens contract {got[:16]}, the config "
                f"expects {sorted(v[:16] for v in expected.values())}"
            )
            raise LensContractError(message)
        size = (record.get("spec") or record.get("contract") or {}).get("input", {})
        size = size.get("size")
        if input_size is not None and size is not None and tuple(size) != input_size:
            message = (
                f"{frames_dir}: lens contract {got[:16]} takes {tuple(size)} video, "
                f"the job's video is {input_size}"
            )
            raise LensContractError(message)
        return got
    templates = known_caches().get(frames_dir.name)
    if templates is not None and templates & expected.keys():
        matching = sorted(templates & expected.keys())
        if input_size is not None:
            matching = [t for t in matching if TEMPLATE_INPUT_SIZE.get(t) == input_size]
            if not matching:
                message = (
                    f"{frames_dir}: the job's video is {input_size}, but none of the "
                    f"configured templates {sorted(templates & expected.keys())} "
                    "takes that size"
                )
                raise LensContractError(message)
        return f"{frames_dir.name}:{matching[0]}" if input_size else frames_dir.name
    message = (
        f"{frames_dir}: no {SPEC_JSON} and not a known lens cache "
        f"({sorted(known_caches())}); cannot check its lens contract"
    )
    raise LensContractError(message)


def frame_source(
    *, path: str, decoder: Callable[[bytes], npt.ArrayLike], lens: Any = None
) -> PathSource:
    """rbyte PathSource over `{frames_dir}/{:06d}.<ext>`, after the lens check
    (`{job}/{camera}/frames/<dir>/`: the job's video size comes from frame_info)."""
    if lens is not None:
        frames_dir = Path(path).parent
        assert_frames_contract(frames_dir, lens, video_size(frames_dir.parent.parent))
    return PathSource(path=Path(path), decoder=decoder)


class LensContractCallback(pl.Callback):
    """Store the frames' lens contracts in each checkpoint (`ckpt["lens_frames"]`); refuse to
    resume from a checkpoint trained on other frames (cache == checkpoint).

    `ckpt["lens"]` belongs to the model's lens bundle (`rmind.preprocess.bundle`, the lens.yaml
    text). Checkpoints from before bundles keep this table under `ckpt["lens"]` as a mapping;
    `saved_frames_contracts` reads both.
    """

    KEY: Final = "lens_frames"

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
        if self.KEY in checkpoint:
            saved_node = checkpoint[self.KEY]
        elif "lens" in checkpoint and not isinstance(checkpoint["lens"], str):
            saved_node = checkpoint[
                "lens"
            ]  # before bundles: the table was ckpt["lens"]
        else:
            return  # checkpoints from before the contract was recorded
        saved = contracts(saved_node)
        if set(saved.values()) != set(contracts(self.lens).values()):
            message = (
                f"checkpoint lens contract {sorted(saved)} differs from the "
                f"configured frames' {sorted(contracts(self.lens))}"
            )
            raise LensContractError(message)


def saved_frames_contracts(checkpoint: Mapping[str, Any]) -> dict[str, Any] | None:
    """The frames' `d12_frames.lens` node a checkpoint recorded: `ckpt["lens_frames"]`, or a
    pre-bundle checkpoint's `ckpt["lens"]` mapping. None if it recorded none (the key may be
    present with a null value: trained on the JPEGs)."""
    if LensContractCallback.KEY in checkpoint:
        return _plain(checkpoint[LensContractCallback.KEY])
    legacy = checkpoint.get("lens")
    return _plain(legacy) if isinstance(legacy, Mapping) else None
