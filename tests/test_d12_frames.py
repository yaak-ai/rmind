import io
import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from rmind.data.d12_frames import (
    LensContractCallback,
    LensContractError,
    assert_frames_contract,
    contracts,
    decode_png_rgb,
    frame_path,
    frame_source,
)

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
                assert source["_target_"] == "rmind.data.d12_frames.frame_source"
                assert (source["lens"] is None) == (frames == "jpeg")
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


# lens contract of the frozen templates (yaak-ai/lens spec/templates, DIGESTS.json)
D12_V1 = "0cd61930563ba74d068faad6a7c2bb48f02f77b41ec3580afe2d8fb8bd841a06"
D12_V1_720P = "11add57dc84b9f78be1162be756de9e21ce6c30cf9e6a0129f4ade2d208161e1"
KIT_LENS = {"contract_sha256": {"d12_v1": D12_V1, "d12_v1_720p": D12_V1_720P}}


def test_kit_png_config_carries_lens_contract() -> None:
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        kit = compose(config_name="train", overrides=[*OVERRIDES, "d12_frames=kit_png"])
        jpeg = compose(config_name="train", overrides=OVERRIDES)
    assert contracts(kit.d12_frames.lens) == KIT_LENS["contract_sha256"]
    assert jpeg.d12_frames.lens is None


def _frames(tmp_path: Path, name: str, spec_contract: str | None) -> Path:
    directory = tmp_path / "job" / "cam_fork" / "frames" / name
    directory.mkdir(parents=True)
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((144, 256, 3), np.uint8)).save(buffer, format="PNG")
    (directory / "000000.png").write_bytes(buffer.getvalue())
    if spec_contract is not None:
        (directory / "SPEC.json").write_text(
            json.dumps({"contract_sha256": spec_contract})
        )
    return directory


def test_dataloader_asserts_lens_contract(tmp_path: Path) -> None:
    lens_cache = _frames(tmp_path, D12_V1[:16], D12_V1)
    assert assert_frames_contract(lens_cache, KIT_LENS) == D12_V1
    source = frame_source(
        path=str(lens_cache / "{:06d}.png"), decoder=decode_png_rgb, lens=KIT_LENS
    )
    assert source[0].shape == (144, 256, 3)

    other = _frames(tmp_path, "ffffffffffffffff", "f" * 64)
    with pytest.raises(LensContractError, match="frames have lens contract"):
        frame_source(
            path=str(other / "{:06d}.png"), decoder=decode_png_rgb, lens=KIT_LENS
        )
    # no check for frames without a contract (the legacy JPEG config)
    frame_source(path=str(other / "{:06d}.png"), decoder=decode_png_rgb, lens=None)

    kit = _frames(tmp_path, "256x144_kit", None)
    assert assert_frames_contract(kit, KIT_LENS) == "256x144_kit"
    only_other = {"contract_sha256": {"carpernic_v1": "a" * 64}}
    with pytest.raises(LensContractError, match="not a known lens cache"):
        assert_frames_contract(kit, only_other)
    with pytest.raises(LensContractError, match="not a known lens cache"):
        assert_frames_contract(_frames(tmp_path, "256x144", None), KIT_LENS)


def test_checkpoint_records_lens_contract() -> None:
    callback = LensContractCallback(lens=OmegaConf.create(KIT_LENS))
    checkpoint: dict = {}
    callback.on_save_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    assert checkpoint["lens"] == KIT_LENS
    callback.on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    callback.on_load_checkpoint(None, None, {})  # ty:ignore[invalid-argument-type]
    with pytest.raises(LensContractError, match="differs"):
        LensContractCallback(lens=None).on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
