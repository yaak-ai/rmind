import io
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from rmind.data.d12_frames import decode_png_rgb, frame_path

CONFIG = Path(__file__).resolve().parents[1] / "config"
OVERRIDES = [
    "experiment=palletjack/patch_policy/d12_fm",
    "action_mean=[0,0,0]",
    "action_std=[1,1,1]",
]


def test_png_decoder_is_lossless_hwc_rgb() -> None:
    expected = np.random.default_rng(0).integers(0, 256, (144, 256, 3), np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(expected).save(buffer, format="PNG")
    actual = decode_png_rgb(buffer.getvalue())
    assert actual.dtype == np.uint8
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_frame_paths() -> None:
    job = Path("/d12/job")
    assert frame_path(job, "cam_fork", 7, "jpeg") == Path(
        "/d12/job/cam_fork/frames/256x144/000007.jpg"
    )
    assert frame_path(job, "cam_fork", 7, "kit_png") == Path(
        "/d12/job/cam_fork/frames/256x144_kit/000007.png"
    )


@pytest.mark.parametrize(
    ("frames", "suffix", "decoder"),
    [
        ("jpeg", "/frames/256x144/{:06d}.jpg", "simplejpeg.decode_jpeg"),
        (
            "kit_png",
            "/frames/256x144_kit/{:06d}.png",
            "rmind.data.d12_frames.decode_png_rgb",
        ),
    ],
)
def test_frame_source_only_changes_streams(
    frames: str, suffix: str, decoder: str
) -> None:
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        default = compose(config_name="train", overrides=OVERRIDES)
        chosen = compose(
            config_name="train", overrides=[*OVERRIDES, f"d12_frames={frames}"]
        )
    assert default.d12_frames.name == "jpeg"
    for split in ("train", "val"):
        streams = OmegaConf.to_container(
            chosen.datamodule[split].dataset.streams, resolve=True
        )
        assert isinstance(streams, dict)
        for stream in streams.values():
            for source in stream["sources"].values():
                assert source["path"].endswith(suffix)
                assert source["decoder"]["_target_"] == decoder
    # nothing but the frame streams may differ from the legacy default
    left = OmegaConf.to_container(chosen, resolve=True)
    right = OmegaConf.to_container(default, resolve=True)
    assert isinstance(left, dict)
    assert isinstance(right, dict)
    for side in (left, right):
        del side["d12_frames"]
        for split in ("train", "val"):
            del side["datamodule"][split]["dataset"]["streams"]
    assert left == right
