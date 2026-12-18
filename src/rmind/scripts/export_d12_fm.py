"""Export a D12 FM checkpoint with a streaming contract and numerical gates."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import onnx
import onnxruntime as ort
import simplejpeg
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from rmind.models.d12_flow_decoder import OUTPUT_NAMES, D12FlowDecoderStep
from rmind.models.patch_policy_continuous import PatchPolicyContinuous
from rmind.models.patch_policy_decoder import PatchPolicyDecoderStep

PARITY_MAX_ABS = 1e-4

if TYPE_CHECKING:
    from rmind.components.rtc_flow_head import TokenTimeFlowHead


def checkpoint_export_safety(metadata: dict, *, requested_test_only: bool) -> dict:
    fixture = metadata.get("rtc_test_fixture", {})
    if not isinstance(fixture, dict):
        msg = "rtc_test_fixture metadata must be a mapping"
        raise TypeError(msg)
    for field in ("deployable", "head_trained"):
        if field in fixture and type(fixture[field]) is not bool:
            msg = f"rtc_test_fixture.{field} must be boolean"
            raise TypeError(msg)
    if "test_only" in metadata and type(metadata["test_only"]) is not bool:
        msg = "checkpoint test_only must be boolean"
        raise TypeError(msg)
    return {
        "test_only": requested_test_only
        or metadata.get("test_only", False)
        or fixture.get("deployable") is False
        or fixture.get("head_trained") is False,
        "head_trained": fixture.get("head_trained"),
    }


def rtc_export_metadata(
    policy: PatchPolicyContinuous, arguments: argparse.Namespace, *, enabled: bool
) -> dict:
    if not enabled:
        return {"schema": "d12_flow_matching_v1"}
    head = cast("TokenTimeFlowHead", policy.fm_head)
    if not 0 <= arguments.rtc_initial_forecast <= head.max_prefix:
        msg = "initial forecast is outside the trained prefix range"
        raise ValueError(msg)
    if (
        not 1
        <= arguments.rtc_execution_horizon
        <= policy.action_horizon - head.max_prefix
    ):
        msg = "RTC horizon does not cover execution plus the trained latency prefix"
        raise ValueError(msg)
    if arguments.rtc_observation_max_age_ns <= 0:
        msg = "observation freshness bound must be positive"
        raise ValueError(msg)
    return {
        "schema": "d12_flow_matching_rtc_v1",
        "rtc": {
            "variant": head.rtc_variant,
            "prefix_space": "raw_normalized_commands",
            "noise_space": "normalized_actions",
            "time_conditioning": "per_token",
            "final_prefix_clamp": True,
            "forecast_strategy": "last_completed",
            "initial_forecast": arguments.rtc_initial_forecast,
            "max_prefix": head.max_prefix,
            "execution_horizon": arguments.rtc_execution_horizon,
            "observation_max_age_ns": arguments.rtc_observation_max_age_ns,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--rtc-execution-horizon", type=int, default=6)
    parser.add_argument("--rtc-initial-forecast", type=int, default=3)
    parser.add_argument("--rtc-observation-max-age-ns", type=int, default=400000000)
    parser.add_argument(
        "--kv-parity-tol",
        type=float,
        default=PARITY_MAX_ABS,
        help="ONNX parity bound for the new_k/new_v cache outputs only (CPU export drifts "
        "there at ~1e-3 on longer-trained models); actions keep the strict bound",
    )
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(arguments.seed)
    checkpoint_metadata = torch.load(
        arguments.checkpoint, map_location="meta", weights_only=False
    )
    safety = checkpoint_export_safety(
        checkpoint_metadata, requested_test_only=arguments.test_only
    )
    del checkpoint_metadata
    policy = (
        PatchPolicyContinuous
        .load_from_checkpoint(
            arguments.checkpoint, map_location="cpu", weights_only=False
        )
        .eval()
        .to(arguments.device)
    )
    decoder = D12FlowDecoderStep(policy).eval().to(arguments.device)
    rtc_metadata = rtc_export_metadata(policy, arguments, enabled=decoder.rtc_enabled)
    config = OmegaConf.load(arguments.config)
    stages = config.datamodule.val.dataset.samples.pipeline.functions
    builder, positioner, windower = (instantiate(stage.func) for stage in stages[:3])
    job = Path(config.datamodule.val.dataset.samples.inputs.job_dir[-1])
    rows = builder(job_dir=job)
    samples = windower(frames=positioner(row_table=rows))
    sample = samples.row(min(50, len(samples) - 1), named=True)
    batch_data = {}
    for camera in policy.cameras:
        images = [
            simplejpeg.decode_jpeg(
                (job / camera / "frames/256x144" / f"{index:06d}.jpg").read_bytes(),
                colorspace="rgb",
            )
            for index in sample[f"{camera}/frame_idx"]
        ]
        batch_data[camera] = (
            torch.from_numpy(np.stack(images)).unsqueeze(0).to(arguments.device)
        )
    # the goal tokens read their data columns (`relative_*_pose` for a heading model)
    for name in ("speed", *policy.observations):
        column = decoder.goal_inputs.get(name, name)
        batch_data[column] = torch.tensor(
            sample[column], dtype=torch.float32, device=arguments.device
        ).unsqueeze(0)
    batch = {"data": batch_data}
    cache = cast(
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor]",
        tuple(value.to(arguments.device) for value in decoder.empty_cache()),
    )
    noise = torch.randn(1, policy.action_horizon * 3, device=arguments.device)
    prefix_arguments: dict[str, Any] = {}
    rtc_inputs = ()
    if decoder.rtc_enabled:
        clean_prefix = (
            torch.randn(1, policy.action_horizon, 3, device=arguments.device) * 0.1
        )
        prefix_mask = (
            torch.arange(policy.action_horizon, device=arguments.device)[None]
            < arguments.rtc_initial_forecast
        ).float()
        rtc_inputs = (clean_prefix, prefix_mask)
        prefix_arguments = {
            "clean_prefix": (clean_prefix - policy.action_mean) / policy.action_std,
            "prefix_mask": prefix_mask,
        }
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
            inputs = (*images, *observations, *cache, *rotation, noise, *rtc_inputs)
            outputs = decoder(*inputs)
            cache = PatchPolicyDecoderStep.advance(cache, outputs[1], outputs[2])
        features = policy.features(batch)[:, -1]
        reference = (
            policy.fm_sample(features, x0=noise, **prefix_arguments) * policy.action_std
            + policy.action_mean
        )
        eager_error = float((outputs[0] - reference).abs().max())
        if eager_error > PARITY_MAX_ABS:
            message = f"window/streaming parity failed: {eager_error}"
            raise RuntimeError(message)
        changed_inputs = list(inputs)
        changed_inputs[decoder.input_names.index("fm_x0")] = -noise
        changed = decoder(*changed_inputs)[0]
        if torch.equal(outputs[0], changed):
            message = "flow start noise does not affect actions"
            raise RuntimeError(message)
    graph = arguments.output / "model.onnx"
    torch.onnx.export(
        decoder,
        inputs,
        str(graph),
        input_names=list(decoder.input_names),
        output_names=list(OUTPUT_NAMES),
        dynamo=True,
        external_data=True,
        opset_version=18,
    )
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
    errors = {
        name: float(np.max(np.abs(value - expected.detach().cpu().numpy())))
        for name, value, expected in zip(OUTPUT_NAMES, actual, outputs, strict=True)
    }
    bounds = {
        name: PARITY_MAX_ABS if name == "actions" else arguments.kv_parity_tol
        for name in OUTPUT_NAMES
    }
    if any(errors[name] > bounds[name] for name in OUTPUT_NAMES):
        message = f"ONNX parity failed: {errors} (bounds {bounds})"
        raise RuntimeError(message)
    fixtures = {"inputs": [], "outputs": []}
    for section, names, tensors in [
        ("inputs", decoder.input_names, inputs),
        ("outputs", OUTPUT_NAMES, outputs),
    ]:
        for name, tensor in zip(names, tensors, strict=True):
            filename = f"{name}.f32"
            tensor.detach().float().cpu().numpy().tofile(arguments.output / filename)
            fixtures[section].append({
                "name": name,
                "shape": list(tensor.shape),
                "dtype": "float32",
                "file": filename,
            })
    with arguments.checkpoint.open("rb") as checkpoint_stream:
        checkpoint_sha256 = hashlib.file_digest(checkpoint_stream, "sha256").hexdigest()
    manifest = {
        **safety,
        **rtc_metadata,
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
        },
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
        "parity": {"window_vs_streaming_max_abs": eager_error, "onnx_max_abs": errors},
    }
    (arguments.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    sys.stdout.write(json.dumps(manifest["parity"]) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
