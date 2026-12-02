import io
import json
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from rmind.data.d12_frames import (
    KNOWN_CACHES,
    TEMPLATE_INPUT_SIZE,
    LensContractCallback,
    LensContractError,
    assert_frames_contract,
    contracts,
    decode_png_rgb,
    frame_path,
    frame_source,
    known_caches,
    resolve_lens,
    saved_frames_contracts,
    unresolved,
    video_size,
)
from rmind.scripts.export_d12_fm import serving_record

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
        (
            "kit_png_full",
            "/frames/256x144_kit_full/{:06d}.png",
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
    # nothing but the frame streams (and the lens-frame configs' `preprocess`, the model's
    # lens spec) may differ from the legacy default
    left = OmegaConf.to_container(chosen, resolve=True)
    right = OmegaConf.to_container(default, resolve=True)
    assert isinstance(left, dict)
    assert isinstance(right, dict)
    assert "preprocess" not in right
    assert ("preprocess" in left) == (frames != "jpeg")
    for side in (left, right):
        del side["d12_frames"]
        side.pop("preprocess", None)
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
    # ckpt["lens"] belongs to the model's lens bundle (rmind.preprocess.bundle)
    assert checkpoint["lens_frames"] == KIT_LENS
    assert "lens" not in checkpoint
    callback.on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    callback.on_load_checkpoint(None, None, {})  # ty:ignore[invalid-argument-type]
    with pytest.raises(LensContractError, match="differs"):
        LensContractCallback(lens=None).on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    # checkpoints from before bundles kept the table under ckpt["lens"]
    legacy = {"lens": KIT_LENS}
    callback.on_load_checkpoint(None, None, legacy)  # ty:ignore[invalid-argument-type]
    assert saved_frames_contracts(legacy) == KIT_LENS
    with pytest.raises(LensContractError, match="differs"):
        LensContractCallback(lens=None).on_load_checkpoint(None, None, legacy)  # ty:ignore[invalid-argument-type]
    # a JPEG run recorded "no contract": resuming it on kit frames is refused
    with pytest.raises(LensContractError, match="differs"):
        callback.on_load_checkpoint(None, None, {"lens_frames": None})  # ty:ignore[invalid-argument-type]
    # a bundle (YAML text) under ckpt["lens"] is not a frames table
    callback.on_load_checkpoint(None, None, {"lens": "lens_bundle: 1\n"})  # ty:ignore[invalid-argument-type]


def _job(
    tmp_path: Path, name: str, size: tuple[int, int] | None, spec: dict | None
) -> Path:
    camera = tmp_path / name / "cam_fork"
    directory = camera / "frames" / ("256x144_kit" if spec is None else "x")
    directory.mkdir(parents=True)
    if size is not None:
        (camera / "frame_info_cam_fork.txt").write_text(
            f"{size[0]},{size[1]},h264\n1\n"
        )
    if spec is not None:
        (directory / "SPEC.json").write_text(json.dumps(spec))
    return directory


def test_each_job_must_match_its_contracts_input_size(tmp_path: Path) -> None:
    full = _job(tmp_path, "full", (1920, 1080), None)
    small = _job(tmp_path, "small", (1280, 720), None)
    odd = _job(tmp_path, "odd", (640, 480), None)
    source = frame_source(
        path=str(full / "{:06d}.png"), decoder=decode_png_rgb, lens=KIT_LENS
    )
    assert source is not None
    assert (
        assert_frames_contract(small, KIT_LENS, video_size(small.parent.parent))
        == "256x144_kit:d12_v1_720p"
    )
    with pytest.raises(LensContractError, match="takes that size"):
        frame_source(
            path=str(odd / "{:06d}.png"), decoder=decode_png_rgb, lens=KIT_LENS
        )
    only_1080 = {"contract_sha256": {"d12_v1": D12_V1}}
    with pytest.raises(LensContractError, match="takes that size"):
        assert_frames_contract(small, only_1080, (1280, 720))
    # a lens cache: its SPEC.json input size must be the job's video size
    spec = {"contract_sha256": D12_V1, "spec": {"input": {"size": [1920, 1080]}}}
    wrong = _job(tmp_path, "wrong", (1280, 720), spec)
    with pytest.raises(LensContractError, match="takes"):
        frame_source(
            path=str(wrong / "{:06d}.png"), decoder=decode_png_rgb, lens=KIT_LENS
        )
    right = _job(tmp_path, "right", (1920, 1080), spec)
    assert assert_frames_contract(right, KIT_LENS, (1920, 1080)) == D12_V1


def test_digests_and_tables_match_the_pinned_lens() -> None:
    """Cross-repo check: every literal here comes from the pinned lens revision."""
    lens = pytest.importorskip("lens")
    import importlib.metadata  # ruff: ignore[import-outside-top-level]

    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        kit = compose(config_name="train", overrides=[*OVERRIDES, "d12_frames=kit_png"])
    for name, digest in contracts(kit.d12_frames.lens).items():
        assert lens.contract_sha256(lens.legacy_spec(name)) == digest, name
    for name, size in TEMPLATE_INPUT_SIZE.items():
        if name.endswith("_full") and name not in lens.LEGACY_TEMPLATES:
            continue  # full-range templates: not in the pinned lens revision yet
        assert tuple(lens.legacy_spec(name)["input"]["size"]) == size, name
    assert known_caches() == {
        k: frozenset(v["templates"]) for k, v in lens.cache.KNOWN_CACHES.items()
    }
    assert known_caches() == KNOWN_CACHES
    assert kit.d12_frames.lens.serving_template in contracts(kit.d12_frames.lens)
    direct = importlib.metadata.distribution("yaak-lens").read_text("direct_url.json")
    commit = (json.loads(direct or "{}").get("vcs_info") or {}).get("commit_id")
    if commit is None:
        pytest.skip("lens not installed from git; cannot compare the pinned revision")
    assert commit == kit.d12_frames.lens.rev


def test_export_writes_the_serving_sidecar() -> None:
    lens = pytest.importorskip("lens")
    config = OmegaConf.create({"d12_frames": {"name": "kit_png"}})
    record = {"contract_sha256": dict(KIT_LENS["contract_sha256"]), "source": "x"}
    serving = serving_record(record, config, {"checkpoint_sha256": "0" * 64})
    assert serving is not None
    assert serving["template"] == "d12_v1"
    assert serving["sidecar"]["contract_sha256"] == D12_V1
    # per-spec op semantics since lens bundles (older lens: the global id)
    expected = (
        lens.spec_semantics(lens.legacy_spec("d12_v1"))
        if hasattr(lens, "spec_semantics")
        else lens.SEMANTICS_ID
    )
    assert serving["sidecar"]["semantics"] == expected
    assert serving_record(None, config, {}) is None
    only_720 = {"contract_sha256": {"d12_v1_720p": D12_V1_720P}}
    with pytest.raises(LensContractError, match="not one of the training"):
        serving_record(only_720, config, {})


def _full_record(template: str, size: list[int]) -> dict:
    """A SPEC.json of a lens cache made with a (stand-in) full-range template."""
    lens = pytest.importorskip("lens")
    contract = {
        "legacy": template,
        "input": {"size": size, "range": "full", "matrix": "bt709"},
    }
    digest = lens.contract_sha256(contract)
    return {"contract_sha256": digest, "contract": contract, "spec": contract}


def test_kit_png_full_config_leaves_digests_to_resolve() -> None:
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        full = compose(
            config_name="train", overrides=[*OVERRIDES, "d12_frames=kit_png_full"]
        )
    lens = full.d12_frames.lens
    assert unresolved(lens) == ["d12_v1_720p_full", "d12_v1_full"]
    assert contracts(lens) == {}
    assert lens.serving_template == "d12_v1_full"
    for template in unresolved(lens):
        assert template in TEMPLATE_INPUT_SIZE
    # nothing to fill: a pinned config comes back unchanged
    assert resolve_lens(KIT_LENS, []) == KIT_LENS
    assert resolve_lens(None, []) is None


def test_resolve_lens_from_the_cache_spec_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # as with a lens that does not know the full-range templates yet: SPEC.json decides
    monkeypatch.setattr("rmind.data.d12_frames._digest_from_lens", lambda _: None)
    record = _full_record("d12_v1_full", [1920, 1080])
    cache = _job(tmp_path, "job", (1920, 1080), record)
    lens = {"contract_sha256": {"d12_v1_full": None, "d12_v1_720p_full": None}}
    resolved = resolve_lens(lens, [tmp_path / "missing", cache])
    assert resolved is not None
    assert resolved["contract_sha256"]["d12_v1_full"] == record["contract_sha256"]
    assert unresolved(resolved) == ["d12_v1_720p_full"]
    # the filled contract is what the dataloader then asserts
    assert (
        assert_frames_contract(cache, resolved, (1920, 1080))
        == (record["contract_sha256"])
    )
    # a SPEC.json whose contract does not hash to its digest is refused
    forged = {**record, "contract_sha256": D12_V1}
    with pytest.raises(LensContractError, match="does not hash"):
        resolve_lens(lens, [_job(tmp_path, "forged", (1920, 1080), forged)])
    # a template with another template's video size is refused
    odd = _full_record("d12_v1_full", [1280, 720])
    with pytest.raises(LensContractError, match="input size"):
        resolve_lens(lens, [_job(tmp_path, "odd", (1280, 720), odd)])
    # unresolved templates match nothing
    with pytest.raises(LensContractError, match="unresolved"):
        assert_frames_contract(cache, lens, (1920, 1080))
