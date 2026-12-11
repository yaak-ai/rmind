"""Export a D12 FM checkpoint with a streaming contract and numerical gates."""

import argparse
import hashlib
import json
import sys
from itertools import starmap
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import onnxruntime as ort
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import nn

from rmind.components.camera_preprocess import (
    NV12_INPUT,
    SCOPE,
    CameraInput,
    CameraPreprocess,
    load_preprocess,
    scope_onnx_nodes,
)
from rmind.data.d12_frames import LensContractError, contracts, read_frame
from rmind.models.d12_flow_decoder import OUTPUT_NAMES, D12FlowDecoderStep
from rmind.models.patch_policy_continuous import PatchPolicyContinuous
from rmind.models.patch_policy_decoder import PatchPolicyDecoderStep
from rmind.scripts.camera_preprocess_cache import decode_nv12, rmind_commit

PARITY_MAX_ABS = 1e-4
FRAME_CONFIGS = Path(__file__).resolve().parents[3] / "config" / "d12_frames"
# serving engines with preprocessing inside pin these layers to fp32
TRTEXEC_PIN = (
    f"--precisionConstraints=obey --layerPrecisions={SCOPE}/*:fp32 "
    f"--layerOutputTypes={SCOPE}/*:fp32"
)


class InGraphDecoder(nn.Module):
    """The decoder step with camera preprocessing inside: each camera input is
    the raw NV12 frame (uint8 `[1, H * 3 / 2, W]`) instead of the unit RGB tensor."""

    def __init__(
        self, decoder: D12FlowDecoderStep, preprocess: CameraPreprocess
    ) -> None:
        super().__init__()
        self.decoder = decoder
        self.cameras = tuple(decoder.policy.cameras)
        self.preprocess = CameraInput(preprocess)

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cameras = len(self.cameras)
        images = [self.preprocess(frame) for frame in inputs[:cameras]]
        return self.decoder(*images, *inputs[cameras:])


PREPROCESS_ORT_MAX_SHARE = 1e-4
PREPROCESS_ORT_MAX_LSB = 1.01
HALF_LSB = 0.5


def ort_images(
    preprocess: CameraPreprocess, nv12: dict[str, torch.Tensor], output: Path
) -> tuple[dict[str, torch.Tensor], dict]:
    """Each camera's image from the preprocessing subgraph alone in onnxruntime
    (CPU), checked against eager: at most 1 LSB on at most 1e-4 of the values.

    Raises:
        RuntimeError: If onnxruntime's preprocessing is further off.
    """
    module = CameraInput(preprocess).eval().cpu()
    path = output / "preprocess_check.onnx"
    frame = next(iter(nv12.values())).cpu()
    torch.onnx.export(
        module,
        (frame,),
        str(path),
        input_names=["nv12"],
        output_names=["image"],
        dynamo=True,
        external_data=False,
        opset_version=18,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    images, worst = {}, {"max_lsb": 0.0, "share": 0.0}
    for camera, value in nv12.items():
        image = session.run(["image"], {"nv12": value.cpu().numpy()})[0]
        with torch.no_grad():
            eager = module(value.cpu()).numpy()
        lsb = np.abs(image - eager) * 255
        worst["max_lsb"] = max(worst["max_lsb"], float(lsb.max()))
        worst["share"] = max(worst["share"], float((lsb > HALF_LSB).mean()))
        images[camera] = torch.from_numpy(image)
    path.unlink()
    if (
        worst["max_lsb"] > PREPROCESS_ORT_MAX_LSB
        or worst["share"] > PREPROCESS_ORT_MAX_SHARE
    ):
        message = f"onnxruntime preprocessing differs from eager: {worst}"
        raise RuntimeError(message)
    return images, worst


def lens_record(checkpoint: Path, config: DictConfig | ListConfig) -> dict | None:
    """The training frames' lens contract(s) for the manifest.

    From the checkpoint (`LensContractCallback`) when it has one, else from the run
    config's `d12_frames.lens`, else from this repo's `d12_frames` config of the
    run's frame source (runs from before the contract was recorded).

    Raises:
        LensContractError: If checkpoint and run config disagree.
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    configured = OmegaConf.select(config, "d12_frames.lens")
    origin = "run_config"
    if configured is None:
        name = OmegaConf.select(config, "d12_frames.name", default="jpeg")
        configured = OmegaConf.load(FRAME_CONFIGS / f"{name}.yaml").d12_frames.lens
        origin = f"config/d12_frames/{name}.yaml"
    if "lens" in saved:
        if configured is not None and contracts(saved["lens"]) != contracts(configured):
            message = "checkpoint and run config record different lens contracts"
            raise LensContractError(message)
        configured, origin = saved["lens"], "checkpoint"
    found = contracts(configured)
    return {"contract_sha256": found, "source": origin} if found else None


def serving_record(
    lens: dict | None, config: DictConfig | ListConfig, provenance: dict
) -> dict | None:
    """The serving chain for the manifest: `{template, sidecar}`.

    `sidecar` is `lens.sidecar(spec)` of `d12_frames.lens.serving_template` (the run
    config's, else this repo's config for the run's frame source): the frozen template
    the truck's cameras feed (palleter: 1920x1080 UYVY -> d12_v1). cu-infer serves a
    flow engine from it when the engine has no `<engine>.lens.json`, and refuses it
    unless its contract is one of `lens.contract_sha256` (the training frames').

    Raises:
        LensContractError: If the serving template is not one the policy was trained
            on, or the lens package (needed to write the sidecar) is missing.
    """
    if lens is None:
        return None
    template = OmegaConf.select(config, "d12_frames.lens.serving_template")
    if template is None:
        name = OmegaConf.select(config, "d12_frames.name", default="jpeg")
        repo = OmegaConf.load(FRAME_CONFIGS / f"{name}.yaml").d12_frames.lens
        template = None if repo is None else repo.get("serving_template")
    if template is None:
        return None
    try:
        import lens as lens_package  # ruff: ignore[import-outside-top-level]  # private yaak-ai/lens
    except ImportError as error:
        message = (
            "writing the serving lens sidecar needs the lens package (yaak-ai/lens at "
            "the revision in config/d12_frames/kit_png.yaml); pass --no-lens-sidecar to "
            "export without it (serving then needs <engine>.lens.json or an allowlist row)"
        )
        raise LensContractError(message) from error
    spec = lens_package.legacy_spec(str(template))
    digest = lens_package.contract_sha256(spec)
    if digest not in lens["contract_sha256"].values():
        message = (
            f"serving template {template} ({digest[:16]}) is not one of the training "
            f"contracts {sorted(v[:16] for v in lens['contract_sha256'].values())}"
        )
        raise LensContractError(message)
    return {
        "template": str(template),
        "sidecar": lens_package.sidecar(spec, provenance),
    }


def attach_serving(
    lens: dict | None,
    config: DictConfig | ListConfig,
    output: Path,
    checkpoint_sha256: str,
) -> dict | None:
    """Add `serving` to the manifest's lens record and write `model.onnx.lens.json`
    (the same sidecar: copy it to `<engine>.lens.json` after trtexec, or let cu-infer
    read it from the manifest)."""
    serving = serving_record(
        lens,
        config,
        {"exporter": "rmind export_d12_fm", "checkpoint_sha256": checkpoint_sha256},
    )
    if lens is None or serving is None:
        return lens
    (output / "model.onnx.lens.json").write_text(
        json.dumps(serving["sidecar"], indent=2) + "\n"
    )
    return {**lens, "serving": serving}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--no-lens-sidecar",
        action="store_true",
        help="do not write the serving lens sidecar (no lens package installed)",
    )
    parser.add_argument(
        "--camera-preprocess",
        help=(
            "put camera preprocessing inside the graph: a config/camera_preprocess "
            "name (e.g. d12_v1) or YAML path. Camera inputs become raw NV12 frames; "
            "the export fails unless the module reproduces the training frames "
            "byte for byte. No lens sidecar is written."
        ),
    )
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(arguments.seed)
    policy = (
        PatchPolicyContinuous
        .load_from_checkpoint(
            arguments.checkpoint, map_location="cpu", weights_only=False
        )
        .eval()
        .to(arguments.device)
    )
    decoder = D12FlowDecoderStep(policy).eval().to(arguments.device)
    config = OmegaConf.load(arguments.config)
    stages = config.datamodule.val.dataset.samples.pipeline.functions
    builder, positioner, windower = (instantiate(stage.func) for stage in stages[:3])
    job = Path(config.datamodule.val.dataset.samples.inputs.job_dir[-1])
    rows = builder(job_dir=job)
    samples = windower(frames=positioner(row_table=rows))
    sample = samples.row(min(50, len(samples) - 1), named=True)
    batch_data = {}
    frames = OmegaConf.select(config, "d12_frames.name", default="jpeg")
    lens = lens_record(arguments.checkpoint, config)
    for camera in policy.cameras:
        images = [
            read_frame(job, camera, index, frames)
            for index in sample[f"{camera}/frame_idx"]
        ]
        batch_data[camera] = (
            torch.from_numpy(np.stack(images)).unsqueeze(0).to(arguments.device)
        )
    nv12 = {}
    if arguments.camera_preprocess:
        preprocess, preprocess_node = load_preprocess(arguments.camera_preprocess)
        for camera in policy.cameras:
            indices = list(sample[f"{camera}/frame_idx"])
            frames_nv12 = torch.from_numpy(
                decode_nv12(job / camera / "video.mp4", indices)
            )
            made = preprocess.to_u8(frames_nv12)
            trained = torch.stack([
                torch.from_numpy(read_frame(job, camera, index, frames))
                for index in indices
            ])
            if not torch.equal(made, trained):
                differing = int((made != trained).sum())
                message = (
                    f"{preprocess.name} does not reproduce the {frames} training frames "
                    f"of {camera} ({differing} values differ): wrong chain for this model"
                )
                raise RuntimeError(message)
            nv12[camera] = frames_nv12[-1:].to(arguments.device)
    for name in ("speed", *policy.observations):
        batch_data[name] = torch.tensor(
            sample[name], dtype=torch.float32, device=arguments.device
        ).unsqueeze(0)
    batch = {"data": batch_data}
    cache = cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        tuple(value.to(arguments.device) for value in decoder.empty_cache()),
    )
    noise = torch.randn(1, policy.action_horizon * 3, device=arguments.device)
    with torch.no_grad():
        transformed = policy.input_transform(batch)
        for index in range(6):
            images = [
                batch_data[camera][:, index : index + 1].permute(0, 1, 4, 2, 3).float()
                / 255
                for camera in policy.cameras
            ]
            observations = [
                transformed["continuous"][name][:, index : index + 1]
                for name in (
                    "speed",
                    "fork_above_300",
                    "relative_ego_pos",
                    "relative_dropoff_pos",
                    "fork_height",
                )
            ]
            rotation = tuple(
                value.to(arguments.device) for value in decoder.rope(index)
            )
            inputs = (*images, *observations, *cache, *rotation, noise)
            outputs = decoder(*inputs)
            cache = PatchPolicyDecoderStep.advance(cache, outputs[1], outputs[2])
        features = policy.features(batch)[:, -1]
        reference = (
            policy.fm_sample(features, x0=noise) * policy.action_std
            + policy.action_mean
        )
        eager_error = float((outputs[0] - reference).abs().max())
        if eager_error > PARITY_MAX_ABS:
            message = f"window/streaming parity failed: {eager_error}"
            raise RuntimeError(message)
        changed = decoder(*inputs[:-1], -noise)[0]
        if torch.equal(outputs[0], changed):
            message = "flow start noise does not affect actions"
            raise RuntimeError(message)
    exported: nn.Module = decoder
    if nv12:
        exported = InGraphDecoder(decoder, preprocess).eval().to(arguments.device)
        cameras = len(policy.cameras)
        inputs = (*(nv12[camera] for camera in policy.cameras), *inputs[cameras:])
        with torch.no_grad():
            in_graph = exported(*inputs)
        if not all(starmap(torch.equal, zip(in_graph, outputs, strict=True))):
            message = "in-graph preprocessing changes the decoder outputs"
            raise RuntimeError(message)
    graph = arguments.output / "model.onnx"
    torch.onnx.export(
        exported,
        inputs,
        str(graph),
        input_names=list(decoder.input_names),
        output_names=list(OUTPUT_NAMES),
        dynamo=True,
        external_data=True,
        opset_version=18,
    )
    if nv12:
        model = onnx.load(str(graph), load_external_data=False)
        if not scope_onnx_nodes(model):
            message = f"no ONNX node carries the {SCOPE!r} scope"
            raise RuntimeError(message)
        onnx.helper.set_model_props(
            model, {"camera_preprocess": json.dumps(preprocess_node)}
        )
        onnx.save(model, str(graph))
    onnx.checker.check_model(str(graph))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(graph), options, providers=["CPUExecutionProvider"]
    )
    arrays = {
        name: value.detach().cpu().numpy()
        for name, value in zip(decoder.input_names, inputs, strict=True)
    }
    actual = session.run(list(OUTPUT_NAMES), arrays)
    expected_outputs = outputs
    preprocess_parity = None
    if nv12:
        # onnxruntime's CPU kernels do not fuse the lerp's multiply-add like the
        # legacy kernel (and TensorRT) do, so ~1e-6 of pixels round the other way.
        # Check the preprocessing subgraph alone against the training bytes
        # (<= 1 LSB), then the whole graph against eager fed with ORT's images.
        images, preprocess_parity = ort_images(preprocess, nv12, arguments.output)
        with torch.no_grad():
            expected_outputs = decoder(
                *(images[camera].to(arguments.device) for camera in policy.cameras),
                *inputs[len(policy.cameras) :],
            )
    errors = {
        name: float(np.max(np.abs(value - expected.detach().cpu().numpy())))
        for name, value, expected in zip(
            OUTPUT_NAMES, actual, expected_outputs, strict=True
        )
    }
    if max(errors.values()) > PARITY_MAX_ABS:
        message = f"ONNX parity failed: {errors}"
        raise RuntimeError(message)
    fixtures = {"inputs": [], "outputs": []}
    for section, names, tensors in [
        ("inputs", decoder.input_names, inputs),
        ("outputs", OUTPUT_NAMES, outputs),
    ]:
        for name, tensor in zip(names, tensors, strict=True):
            dtype = "uint8" if tensor.dtype == torch.uint8 else "float32"
            filename = f"{name}.{'u8' if dtype == 'uint8' else 'f32'}"
            array = tensor.detach().cpu().numpy()
            array.astype(dtype).tofile(arguments.output / filename)
            fixtures[section].append({
                "name": name,
                "shape": list(tensor.shape),
                "dtype": dtype,
                "file": filename,
            })
    with arguments.checkpoint.open("rb") as checkpoint_stream:
        checkpoint_sha256 = hashlib.file_digest(checkpoint_stream, "sha256").hexdigest()
    if nv12:
        lens = None
    elif not arguments.no_lens_sidecar:
        lens = attach_serving(lens, config, arguments.output, checkpoint_sha256)
    manifest = {
        "schema": "d12_flow_matching_v1",
        "action_head": "fm",
        "onnx": "model.onnx",
        "checkpoint": str(arguments.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "cameras": list(policy.cameras),
        "image": {
            "height": 144,
            "width": 256,
            "layout": "BTCHW",
            "normalization": "unit_rgb",
            "crop": None,
            "frames": frames,
            # in-graph preprocessing: camera inputs are raw NV12 frames and the graph
            # makes the image above; null = the caller feeds that image itself
            "preprocess": None
            if not nv12
            else {
                "input": NV12_INPUT,
                "shape": list(next(iter(nv12.values())).shape),
                "dtype": "uint8",
                "name": preprocess.name,
                "scope": SCOPE,
                "trtexec_pin": TRTEXEC_PIN,
                "config": preprocess_node,
                "rmind_commit": rmind_commit(),
            },
        },
        # lens/v1 contract(s) of the training frames; serving asserts its plan's
        # contract_sha256 is one of these (null: trained on non-lens frames).
        # `serving.sidecar`: lens.sidecar() of the truck's chain, which cu-infer uses
        # for the per-kit engine built from this ONNX.
        "lens": lens,
        "observations": {
            "history": 6,
            "hz": 5,
            "goal_scale_m": 10.0,
            "fork_height_scale_m": 2.3,
            "fork_height_fresh_ns": 250000000,
        },
        "actions": {
            "order": ["traction", "steering", "fork1"],
            "hz": 30,
            "horizon": policy.action_horizon,
            "near_horizon": policy.near_horizon,
            "space": "raw_normalized_commands",
            "mean": policy.action_mean.cpu().tolist(),
            "std": policy.action_std.cpu().tolist(),
        },
        "fm": {
            "steps": policy.fm_inference_steps,
            "x0": "sample",
            "seed": arguments.seed,
            "noise_width": policy.action_horizon * 3,
        },
        "cache": {
            "frames": 5,
            "layers": policy.encoder.num_layers,
            "heads": policy.encoder.num_heads,
            "tokens_per_frame": policy.encoder.tokens_per_frame,
            "head_dim": policy.encoder.head_dim,
            "rope_base": policy.encoder.rope_base,
        },
        "fixture": {
            "job": job.name,
            "frame_indices": sample["cam_fork/frame_idx"],
            **fixtures,
        },
        "parity": {
            "window_vs_streaming_max_abs": eager_error,
            "onnx_max_abs": errors,
            "onnx_preprocess": preprocess_parity,
        },
    }
    (arguments.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    sys.stdout.write(json.dumps(manifest["parity"]) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
