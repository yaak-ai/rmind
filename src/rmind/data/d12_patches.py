"""Cache of the frozen image encoder's patches for D12 recordings.

One float16 `.npy` of `(frames, patches, dim)` per job, camera and variant, encoded in
float32 from the JPEGs the pixel streams read. Variant 0 is clean; variant `v > 0` is the
experiment's train-time augmentation with parameters drawn once for the whole recording,
as a clip's frames share them online. Pictures a 10 Hz render repeats on the ~30 Hz grid
(`sim_job.json: frame_repeat`) are encoded once.

Simulated pictures without the scanned hall, which a simulator short of GPU memory renders
on white, are refused before they are encoded.

Files sit under a digest of the encoder (weights and config) and the image transform, and
are named after the recording's frame stamps, JPEG sizes and truck look. Reading every JPEG
to hash it would cost as much as encoding it.
"""

import hashlib
import json
import os
import resource
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from threading import Lock
from typing import final, override

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pydantic import validate_call
from rbyte.streams.base import StreamSource
from torch import Tensor

from rmind.data.d12 import truck_look

ENCODER_BATCH = 256
ENCODING_VERSION = 1  # bump when `_Encoder` computes something else
WHITE = 250  # every channel at least this
MAX_WHITE_SHARE = (
    0.5  # of a picture: with the hall at most 0.25, without it at least 0.88
)


@cache
def _open(path: Path) -> np.ndarray:
    """One mapping per file for all loader threads: each holds a file descriptor."""
    return np.load(path, mmap_mode="r")


@final
class PatchSource(StreamSource[int]):
    """Cached patches by raw frame index, each read from one randomly drawn variant."""

    @validate_call
    def __init__(self, *, paths: tuple[Path, ...], repeat: int) -> None:
        self._paths = paths
        self._repeat = repeat

    @override
    def __getitem__(self, indexes: int | Sequence[int]) -> Tensor:
        variant = self._paths[int(torch.randint(len(self._paths), ()))]
        return torch.from_numpy(_open(variant)[np.asarray(indexes) // self._repeat])


class _Encoder:
    def __init__(self, config: DictConfig, cache: Path, device: str) -> None:
        self.encoder = instantiate(config.model.image_encoder).eval().to(device)
        self.transform = instantiate(config.image_transform)
        self.device = device
        description = json.dumps(
            {
                "image_encoder": OmegaConf.to_container(
                    config.model.image_encoder, resolve=True
                ),
                "image_transform": OmegaConf.to_container(
                    config.image_transform, resolve=True
                ),
            },
            indent=2,
        )
        digest = hashlib.sha256(f"{ENCODING_VERSION}{description}".encode())
        for tensor in self.encoder.state_dict().values():
            digest.update(tensor.cpu().numpy().tobytes())
        self.directory = cache / digest.hexdigest()[:16]
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "encoder.json").write_text(description)
        self.lock = Lock()
        self.encoded = 0

    def paths(
        self, job: str, camera: str, source: DictConfig, variants: int
    ) -> dict[str, object]:
        """The recording's `PatchSource` arguments, after encoding what is missing.

        Raises:
            ValueError: if a simulated picture lacks the hall.
        """
        template = Path(source.path)
        job_dir = template.parents[3]
        metadata = job_dir / "sim_job.json"
        repeat = (
            json.loads(metadata.read_text()).get("frame_repeat", 1)
            if metadata.is_file()
            else 1
        )
        stamps = (job_dir / camera / f"frame_info_{camera}.txt").read_bytes()
        frames = range(0, len(stamps.split()) - 1, repeat)
        sizes = [Path(str(template).format(frame)).stat().st_size for frame in frames]
        content = repr((truck_look(job_dir), repeat, sizes)).encode()
        key = hashlib.sha256(stamps + content).hexdigest()[:16]
        paths = [
            self.directory / f"{job}-{camera}-{key}-{variant}.npy"
            for variant in range(variants)
        ]
        missing = [v for v, path in enumerate(paths) if not path.is_file()]
        if missing:
            images = instantiate(source)[list(frames)]
            white = (images.amin(-1) >= WHITE).float().mean((1, 2)) > MAX_WHITE_SHARE
            if metadata.is_file() and white.any():
                msg = f"{job_dir}/{camera}: {int(white.sum())} of {len(white)} pictures lack the hall"
                raise ValueError(msg)
            for variant in missing:
                partial = paths[variant].with_suffix(f".{os.getpid()}.tmp")
                with partial.open("wb") as stream:
                    np.save(
                        stream, self._encode(images, f"{key}-{variant}", variant > 0)
                    )
                partial.replace(paths[variant])
        return {"paths": [str(path) for path in paths], "repeat": repeat}

    @torch.inference_mode()
    def _encode(self, images: Tensor, name: str, augment: bool) -> np.ndarray:  # ruff: ignore[boolean-type-hint-positional-argument]
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8])
        patches = []
        with (
            self.lock,
            torch.random.fork_rng(devices=[]),
            # TF32 in the patch embedding moves the output by up to 1.5 (of 170)
            torch.backends.cudnn.flags(enabled=True, allow_tf32=False),
        ):
            self.transform.train(augment)
            for batch in images.split(ENCODER_BATCH):
                # the same seed draws the same augmentation for every batch
                torch.default_generator.manual_seed(seed)
                encoded = self.encoder(self.transform(batch.to(self.device)))
                patches.append(encoded.half().cpu())
            self.encoded += len(images)
        return torch.cat(patches).numpy()


def cache_patches(
    config: DictConfig,
    cache: Path,
    *,
    augmented: int = 0,
    device: str = "cuda",
    workers: int = 16,
) -> int:
    """Replace the datamodule's camera streams by cached patches, encoding what the
    cache lacks. Training draws one of `1 + augmented` variants per clip and camera,
    validation reads the clean one. Returns the number of encoded images."""
    _, limit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, limit))  # a file per mapping
    encoder = _Encoder(config, cache, device)
    with ThreadPoolExecutor(workers) as pool:
        for split, variants in (("train", 1 + augmented), ("val", 1)):
            streams = config.datamodule[split].dataset.streams
            cached = {}
            for camera in config.cameras:
                stream = streams[camera]
                arguments = pool.map(
                    lambda item, camera=camera, variants=variants: encoder.paths(
                        item[0], camera, item[1], variants
                    ),
                    stream.sources.items(),
                )
                cached[f"{camera}_patches"] = {
                    "index": stream.index,
                    "sources": {
                        job: {"_target_": "rmind.data.d12_patches.PatchSource"} | paths
                        for job, paths in zip(stream.sources, arguments, strict=True)
                    },
                }
            config.datamodule[split].dataset.streams = cached
    return encoder.encoded
