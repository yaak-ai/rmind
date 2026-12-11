"""Make (or check) a lossless training-frame cache with a camera preprocessing module.

Decodes each camera video to NV12 with ffmpeg (CPU, or NVDEC with `--hwaccel
cuda`; both are bit-exact decoders), runs the `camera_preprocess` chain on a
backend, and writes 8-bit RGB PNGs:

    {job}/{camera}/frames/{dir}/{frame_idx:06d}.png      (+ SOURCE.json)

Backends run the same module: `torch` (eager, `--device cpu|cuda`),
`onnxruntime` (its exported graph on CPU) and `tensorrt` (the graph as a strongly
typed engine on the GPU, as served). `--compare DIR` checks every frame against an
existing cache instead of (or as well as) writing; `--limit` and `--no-write` make
it a benchmark. The summary reports time per stage and frames per second.

    python -m rmind.scripts.camera_preprocess_cache --root /data/d12 --jobs JOB [JOB...] \\
        --preprocess d12_v1 --backend torch --device cuda --compare 256x144_kit --no-write
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image
from torch import nn

from rmind.components.camera_preprocess import CameraPreprocess, load_preprocess

# ffmpeg binary (env RMIND_FFMPEG): NVDEC (`--hwaccel cuda`) needs a build that
# loads the system libcuda
FFMPEG = os.environ.get("RMIND_FFMPEG", "ffmpeg")
CAMERAS = ("cam_fork", "cam_left_forward", "cam_right_forward")
Backend = Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]]


class ToU8(nn.Module):
    def __init__(self, preprocess: CameraPreprocess) -> None:
        super().__init__()
        self.preprocess = preprocess

    def forward(self, nv12: torch.Tensor) -> torch.Tensor:
        return self.preprocess.to_u8(nv12)


def export_onnx(
    preprocess: CameraPreprocess, shape: tuple[int, ...], path: Path
) -> None:
    torch.onnx.export(
        ToU8(preprocess).eval(),
        (torch.zeros(shape, dtype=torch.uint8),),
        str(path),
        input_names=["nv12"],
        output_names=["rgb"],
        dynamo=True,
        external_data=False,
        opset_version=18,
    )


def torch_backend(preprocess: CameraPreprocess, device: str) -> Backend:
    module = preprocess.to(device).eval()

    def run(frames: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        with torch.no_grad():
            out = module.to_u8(torch.from_numpy(frames).to(device, non_blocking=True))
        return out.cpu().numpy()

    return run


def onnxruntime_backend(
    preprocess: CameraPreprocess, shape: tuple[int, ...], threads: int, work: Path
) -> Backend:
    import onnxruntime as ort

    path = work / f"preprocess_{'x'.join(map(str, shape))}.onnx"
    export_onnx(preprocess, shape, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )

    def run(frames: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        return session.run(["rgb"], {"nv12": frames})[0]

    return run


def tensorrt_backend(
    preprocess: CameraPreprocess, shape: tuple[int, ...], work: Path
) -> Backend:
    import tensorrt as trt

    path = work / f"preprocess_{'x'.join(map(str, shape))}.onnx"
    export_onnx(preprocess, shape, path)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        message = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(message)
    config = builder.create_builder_config()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        message = "TensorRT build failed"
        raise RuntimeError(message)
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    stream = torch.cuda.Stream()
    source = torch.empty(shape, dtype=torch.uint8, device="cuda")
    target = torch.empty(
        tuple(engine.get_tensor_shape("rgb")), dtype=torch.uint8, device="cuda"
    )
    context.set_tensor_address("nv12", source.data_ptr())
    context.set_tensor_address("rgb", target.data_ptr())

    def run(frames: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        with torch.cuda.stream(stream):
            source[: len(frames)].copy_(torch.from_numpy(frames), non_blocking=True)
            context.execute_async_v3(stream.cuda_stream)
            out = target[: len(frames)].cpu()
        return out.numpy()

    return run


def probe(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    width, height = (int(v) for v in out.strip().split(","))
    return width, height


def decode(
    video: Path,
    width: int,
    height: int,
    batch: int,
    limit: int | None,
    hwaccel: str | None,
) -> Iterator[npt.NDArray[np.uint8]]:
    """NV12 frames `[<=batch, H * 3 / 2, W]` in encoded order, no conversion.

    Yields:
        Batches of frames.

    Raises:
        RuntimeError: If ffmpeg fails or emits a partial frame.
    """
    command = [FFMPEG, "-v", "error"]
    if hwaccel:
        command += ["-hwaccel", hwaccel]
    command += ["-i", str(video), "-fps_mode", "passthrough"]
    if limit:
        command += ["-frames:v", str(limit)]
    command += ["-f", "rawvideo", "-pix_fmt", "nv12", "-"]
    size = width * height * 3 // 2
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        if process.stdout is None:
            message = "ffmpeg has no stdout"
            raise RuntimeError(message)
        while True:
            data = process.stdout.read(size * batch)
            if not data:
                break
            if len(data) % size:
                message = f"{video}: short frame"
                raise RuntimeError(message)
            yield np.frombuffer(data, np.uint8).reshape(-1, height * 3 // 2, width)
    if process.returncode:
        message = f"{video}: ffmpeg exit {process.returncode}"
        raise RuntimeError(message)


def decode_nv12(video: Path, frames: list[int]) -> npt.NDArray[np.uint8]:
    """Decode the given 0-based encoded frames of a video to NV12 `[N, H * 3 / 2, W]`.

    Raises:
        ValueError: If ffmpeg returns a different number of frames.
    """
    width, height = probe(video)
    wanted = sorted(set(frames))
    selected = "+".join(f"eq(n\\,{index})" for index in wanted)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video),
        "-fps_mode",
        "passthrough",
        "-vf",
        f"select={selected}",
        "-frames:v",
        str(len(wanted)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "nv12",
        "-",
    ]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    decoded = np.frombuffer(raw, np.uint8).reshape(-1, height * 3 // 2, width)
    if len(decoded) != len(wanted):
        message = f"{video}: decoded {len(decoded)} of {len(wanted)} frames"
        raise ValueError(message)
    order = {index: row for row, index in enumerate(wanted)}
    return decoded[[order[index] for index in frames]].copy()


def rmind_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def save_png(image: npt.NDArray[np.uint8], path: Path) -> None:
    Image.fromarray(image).save(path, compress_level=6)


def read_png(path: Path) -> npt.NDArray[np.uint8]:
    return np.asarray(Image.open(path).convert("RGB"))


def process_video(
    camera_dir: Path,
    arguments: argparse.Namespace,
    node: dict,
    backend_for: Callable[[tuple[int, ...]], Backend],
    pool: ThreadPoolExecutor,
    seconds: dict[str, float],
) -> dict[str, Any]:
    video = camera_dir / "video.mp4"
    width, height = probe(video)
    shape = (arguments.batch, height * 3 // 2, width)
    run = backend_for(shape)
    write = not arguments.no_write
    partial = camera_dir / "frames" / f".{arguments.dir}.partial"
    if write:
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
    pending: list[Future[None]] = []
    checks: list[tuple[Future[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]]] = []
    count, differing, frames_differing = 0, 0, 0
    reference = camera_dir / "frames" / arguments.compare if arguments.compare else None
    started = time.perf_counter()
    frames_iter = decode(
        video, width, height, arguments.batch, arguments.limit, arguments.hwaccel
    )
    while True:
        t0 = time.perf_counter()
        frames = next(frames_iter, None)
        t1 = time.perf_counter()
        seconds["decode"] += t1 - t0
        if frames is None:
            break
        if len(frames) < arguments.batch:
            padded = np.zeros(shape, np.uint8)
            padded[: len(frames)] = frames
            images = run(padded)[: len(frames)]
        else:
            images = run(frames)
        seconds["preprocess"] += time.perf_counter() - t1
        for offset, image in enumerate(images):
            index = count + offset
            if write:
                pending.append(
                    pool.submit(save_png, image, partial / f"{index:06d}.png")
                )
            if reference is not None:
                checks.append((
                    pool.submit(read_png, reference / f"{index:06d}.png"),
                    image,
                ))
        count += len(images)
        t2 = time.perf_counter()
        for future in pending:
            future.result()
        for future, image in checks:
            diff = int(np.count_nonzero(future.result() != image))
            differing += diff
            frames_differing += diff > 0
        pending.clear()
        checks.clear()
        seconds["write_or_compare"] += time.perf_counter() - t2
    elapsed = time.perf_counter() - started
    if write:
        info = (camera_dir / f"frame_info_{camera_dir.name}.txt").read_text().split()
        if not arguments.limit and count != len(info) - 1:
            shutil.rmtree(partial)
            message = f"{video}: decoded {count}, frame_info says {len(info) - 1}"
            raise RuntimeError(message)
        (partial / "SOURCE.json").write_text(
            json.dumps(
                {
                    "video": str(video),
                    "width": width,
                    "height": height,
                    "frames": count,
                    "camera_preprocess": node,
                    "rmind_commit": rmind_commit(),
                    "backend": arguments.backend,
                    "device": arguments.device,
                },
                indent=1,
            )
            + "\n"
        )
        final = camera_dir / "frames" / arguments.dir
        if final.exists():
            shutil.rmtree(final)
        partial.rename(final)
    return {
        "video": str(video),
        "size": f"{width}x{height}",
        "frames": count,
        "seconds": round(elapsed, 3),
        "fps": round(count / elapsed, 1) if elapsed else None,
        "values_differing": differing if reference else None,
        "frames_differing": frames_differing if reference else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--jobs", nargs="+", required=True)
    parser.add_argument("--cameras", nargs="+", default=list(CAMERAS))
    parser.add_argument("--preprocess", default="d12_v1")
    parser.add_argument(
        "--dir", help="output frame directory (default 256x144_<chain>)"
    )
    parser.add_argument(
        "--backend", choices=["torch", "onnxruntime", "tensorrt"], default="torch"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--io-threads", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--hwaccel", help="ffmpeg hwaccel for decoding, e.g. cuda")
    parser.add_argument("--compare", help="existing frame directory to check against")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="first N frames per video (benchmark)"
    )
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args()
    preprocess, node = load_preprocess(arguments.preprocess)
    arguments.dir = arguments.dir or f"256x144_{preprocess.name}"
    if arguments.no_write and not arguments.compare and not arguments.limit:
        parser.error("--no-write needs --compare or --limit")
    torch.set_num_threads(arguments.threads)
    work = Path(tempfile.mkdtemp(prefix="camera_preprocess_"))
    backends: dict[tuple[int, ...], Backend] = {}

    def backend_for(shape: tuple[int, ...]) -> Backend:
        if shape not in backends:
            if arguments.backend == "torch":
                backends[shape] = torch_backend(preprocess, arguments.device)
            elif arguments.backend == "onnxruntime":
                backends[shape] = onnxruntime_backend(
                    preprocess, shape, arguments.threads, work
                )
            else:
                backends[shape] = tensorrt_backend(preprocess, shape, work)
        return backends[shape]

    seconds: dict[str, float] = defaultdict(float)
    videos, failed = [], []
    started = time.perf_counter()
    with ThreadPoolExecutor(arguments.io_threads) as pool:
        for job in arguments.jobs:
            for camera in arguments.cameras:
                camera_dir = arguments.root / job / camera
                if not (camera_dir / "video.mp4").is_file():
                    continue
                try:
                    result = process_video(
                        camera_dir, arguments, node, backend_for, pool, seconds
                    )
                except Exception as error:  # ruff: ignore[blind-except]
                    failed.append(f"{camera_dir}: {error}")
                    continue
                videos.append(result)
                sys.stdout.write(json.dumps(result) + "\n")
                sys.stdout.flush()
    shutil.rmtree(work, ignore_errors=True)
    elapsed = time.perf_counter() - started
    frames = sum(v["frames"] for v in videos)
    summary = {
        "preprocess": preprocess.name,
        "backend": arguments.backend,
        "device": arguments.device,
        "threads": arguments.threads,
        "hwaccel": arguments.hwaccel,
        "batch": arguments.batch,
        "videos": len(videos),
        "frames": frames,
        "seconds": round(elapsed, 2),
        "fps": round(frames / elapsed, 1) if elapsed else None,
        "ms_per_frame": {
            k: round(1000 * v / max(frames, 1), 3) for k, v in seconds.items()
        },
        "compare": arguments.compare,
        "values_differing": sum(v["values_differing"] or 0 for v in videos)
        if arguments.compare
        else None,
        "frames_differing": sum(v["frames_differing"] or 0 for v in videos)
        if arguments.compare
        else None,
        "failed": failed,
    }
    sys.stdout.write(json.dumps(summary) + "\n")
    if arguments.report:
        arguments.report.write_text(
            json.dumps({"summary": summary, "videos": videos}, indent=1) + "\n"
        )
    sys.exit(1 if failed or summary["values_differing"] else 0)


if __name__ == "__main__":
    main()
