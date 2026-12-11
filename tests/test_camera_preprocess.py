from pathlib import Path

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image

from rmind.components.camera_preprocess import (
    SCOPE,
    CameraInput,
    CameraPreprocess,
    Nv12ToRgb,
    ResizeAntialiased,
    ResizeBilinear,
    RoundU8,
    precision_violations,
    scope_onnx_nodes,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "camera_preprocess"


def nv12(batch: int, height: int, width: int, seed: int = 0) -> torch.Tensor:
    generator = np.random.default_rng(seed)
    frame = generator.integers(0, 256, (batch, height * 3 // 2, width), np.uint8)
    return torch.from_numpy(frame)


def d12_v1() -> CameraPreprocess:
    return instantiate(OmegaConf.load(CONFIG / "d12_v1.yaml").camera_preprocess)


@pytest.mark.parametrize(("height", "width"), [(1080, 1920), (720, 1280)])
def test_d12_v1_makes_the_256x144_cache_image(height: int, width: int) -> None:
    image = d12_v1().to_u8(nv12(2, height, width))
    assert image.shape == (2, 144, 256, 3)
    assert image.dtype == torch.uint8


def test_colour_on_sampled_pixels_equals_full_conversion() -> None:
    frame = nv12(2, 108, 192)
    rows = torch.tensor([0, 3, 4, 50, 107])
    columns = torch.tensor([0, 1, 2, 99, 191])
    full = Nv12ToRgb()(frame)[..., rows, :][..., columns]
    assert torch.equal(Nv12ToRgb.sampled(frame, rows, columns), full)


def test_chain_fast_path_equals_op_by_op() -> None:
    chain = d12_v1()
    frame = nv12(2, 1080, 1920, seed=1)
    x = frame
    for op in chain:
        x = op(x)
    assert torch.equal(chain(frame), x)


def test_colour_is_bt709_limited_range() -> None:
    # Y=16 / 235 with neutral chroma are black / white; one saturated red pixel
    frame = torch.full((1, 6, 4), 128, dtype=torch.uint8)
    frame[0, :4, :2] = 16
    frame[0, :4, 2:] = 235
    rgb = Nv12ToRgb()(frame)
    assert rgb[0, :, 0, 0].tolist() == [0.0, 0.0, 0.0]
    assert rgb[0, :, 0, 3].tolist() == [255.0, 255.0, 255.0]


def fma_bilinear(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """The legacy kernel in numpy: fp32 coordinates, lerps rounded once (FMA)."""

    def axis(size_in: int, size_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        o = np.arange(size_out, dtype=np.float32)
        a = ((o + np.float32(0.5)) * np.float32(size_in)).astype(np.float32)
        x = (
            a.astype(np.float64) * np.float64(np.float32(1) / np.float32(size_out))
            - 0.5
        )
        x = x.astype(np.float32)
        x0 = np.floor(x)
        d = (x - x0).astype(np.float32)
        i0 = x0.astype(np.int64)
        return np.clip(i0, 0, size_in - 1), np.clip(i0 + 1, 0, size_in - 1), d

    def lerp(d: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        diff = (b - a).astype(np.float32)
        return (d.astype(np.float64) * diff + a).astype(np.float32)

    x0, x1, dx = axis(image.shape[-1], width)
    y0, y1, dy = axis(image.shape[-2], height)
    r0, r1 = image[..., y0, :], image[..., y1, :]
    top = lerp(dx, r0[..., x0], r0[..., x1])
    bottom = lerp(dx, r1[..., x0], r1[..., x1])
    return np.clip(np.rint(lerp(dy[:, None], top, bottom)), 0, 255)


def test_bilinear_matches_the_legacy_kernel_arithmetic() -> None:
    image = (
        np.random.default_rng(2).integers(0, 256, (1, 3, 324, 576)).astype(np.float32)
    )
    ours = RoundU8()(ResizeBilinear([256, 144])(torch.from_numpy(image))).numpy()
    np.testing.assert_array_equal(ours, fma_bilinear(image, 256, 144))


@pytest.mark.parametrize(
    ("size_in", "size_out"), [((576, 320), (224, 224)), ((640, 360), (256, 144))]
)
def test_antialiased_resize_is_pillow_exact(
    size_in: tuple[int, int], size_out: tuple[int, int]
) -> None:
    image = np.random.default_rng(3).integers(
        0, 256, (size_in[1], size_in[0], 3), np.uint8
    )
    expected = np.asarray(
        Image.fromarray(image).resize(size_out, Image.Resampling.BILINEAR)
    )
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
    ours = ResizeAntialiased(size_out)(x)[0].permute(1, 2, 0).to(torch.uint8).numpy()
    np.testing.assert_array_equal(ours, expected)


def layer(name: str, *datatypes: str, metadata: str = "") -> dict:
    return {
        "Name": name,
        "Metadata": metadata,
        "Inputs": [{"Datatype": datatypes[0]}],
        "Outputs": [{"Datatype": d} for d in datatypes[1:]],
    }


def test_precision_check_flags_reduced_precision_preprocessing_only() -> None:
    information = {
        "Layers": [
            layer(
                "__myl_Cast",
                "UInt8",
                "Float",
                metadata=f"[ONNX Layer: {SCOPE}/node_cast]",
            ),
            layer(f"{SCOPE}/node_round", "Half", "Half"),
            layer("node_matmul", "Half", "Half"),
            {
                "Name": f"{SCOPE}/node_add",
                "Inputs": [{"Format/Datatype": "Row major linear FP16 format"}],
                "Outputs": [],
            },
        ]
    }
    violations = precision_violations(information)
    flagged = [f"{SCOPE}/node_round", f"{SCOPE}/node_add"]
    assert [v.split(":")[0] for v in violations] == flagged
    assert all(SCOPE in v for v in violations)


def test_precision_check_needs_detailed_layers_with_the_scope() -> None:
    with pytest.raises(ValueError, match="no layer details"):
        precision_violations({"Layers": ["node_a", "node_b"]})
    with pytest.raises(ValueError, match="scope"):
        precision_violations({"Layers": [layer("node_matmul", "Float", "Float")]})


def test_exported_preprocessing_is_scoped_fp32(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.preprocess = CameraInput(d12_v1())

        def forward(self, frame: torch.Tensor) -> torch.Tensor:
            return self.preprocess(frame).mean() * 2

    path = tmp_path / "model.onnx"
    torch.onnx.export(
        Model().eval(), (nv12(1, 108, 192),), str(path), dynamo=True, opset_version=18
    )
    model = onnx.load(str(path))
    assert scope_onnx_nodes(model) > 0
    nodes = model.graph.node
    scoped = [n for n in nodes if n.name.startswith(f"{SCOPE}/")]
    assert any(n.op_type == "Round" for n in scoped)
    assert not any(
        n.name.startswith(f"{SCOPE}/") for n in nodes if n.op_type == "ReduceMean"
    )
    # the eager-only float64 lerp must not reach the graph
    double = onnx.TensorProto.DOUBLE
    assert not any(
        a.name == "to" and a.i == double
        for n in nodes
        if n.op_type == "Cast"
        for a in n.attribute
    )
