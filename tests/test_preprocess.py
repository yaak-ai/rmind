"""`preprocess`: the lens spec in the training config, the sizes derived from it, and the bundle
(lens.yaml) that travels with checkpoints, W&B artifacts, ONNX files and engines."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from rmind.preprocess.transform import LensTail

lens = pytest.importorskip("lens")  # private yaak-ai/lens

from rmind.preprocess import (  # ruff: ignore[module-import-not-at-top-of-file]
    grid,
    num_patches,
    out_hw,
    preprocess_spec,
    shape,
)
from rmind.preprocess.bundle import (  # ruff: ignore[module-import-not-at-top-of-file]
    BUNDLE_CALLBACK,
    KEY,
    LensBundleCallback,
    LensBundleError,
    LensWandbLogger,
    check_checkpoint,
    embed_onnx,
    with_lens_bundle,
    write_bundle_dir,
)

CONFIG = Path(__file__).resolve().parents[1] / "config"
CT = "experiment=yaak/control_transformer/"
SPEC_256: dict = OmegaConf.to_container(  # ty:ignore[invalid-assignment]
    OmegaConf.load(CONFIG / "preprocess/yaak/control_transformer_256.yaml").spec
)


def _compose(*overrides: str) -> Any:
    with initialize_config_dir(config_dir=str(CONFIG), version_base=None):
        return compose(config_name="train", overrides=list(overrides))


def _spec(**resize: Any) -> dict:
    spec = copy.deepcopy(SPEC_256)
    spec["ops"][1] = {
        "op": "resize",
        "filter": "pil_bilinear",
        "border": "image",
        **resize,
    }
    return spec


def test_resolvers_derive_sizes_from_the_spec() -> None:
    assert out_hw(SPEC_256) == [256, 256]
    assert grid(SPEC_256, 16) == [16, 16]
    assert num_patches(SPEC_256, 16) == 256  # ruff: ignore[magic-value-comparison]
    assert shape(SPEC_256, 1, 6) == [1, 6, 3, 256, 256]
    wide = _spec(size=[400, 224])
    assert out_hw(wide) == [224, 400]
    assert grid(wide, 16) == [14, 25]
    assert num_patches(wide, 16) == 350  # ruff: ignore[magic-value-comparison]
    with pytest.raises(ValueError, match="not a whole number of 16x16 patches"):
        grid(_spec(size=[400, 225]), 16)
    d12 = preprocess_spec({"template": "d12_v1_full"})
    assert out_hw(d12) == [144, 256]
    assert grid(d12, 16) == [9, 16]
    with pytest.raises(ValueError, match="exactly one"):
        preprocess_spec({"spec": SPEC_256, "template": "d12_v1"})


def _image_free(config: Any) -> dict:
    tree = OmegaConf.to_container(config, resolve=True)
    assert isinstance(tree, dict)
    tree.pop("preprocess", None)
    del tree["model"]["episode_builder"]["input_transform"]["_args_"][2]["modules"][
        "image"
    ]
    return tree


def test_control_transformer_follows_the_spec() -> None:
    default = _compose(f"{CT}pretrain")
    square = _compose(f"{CT}pretrain_lens")
    wide = _compose(f"{CT}pretrain_lens_400x224")
    # same model as the default but for the image transform (derived values included)
    assert _image_free(square) == _image_free(default)
    assert "preprocess" not in default
    for config, hw, rows_cols, patches in (
        (square, [256, 256], [16, 16], 256),
        (wide, [224, 400], [14, 25], 350),
    ):
        model = config.model
        backbone = model.episode_builder.embeddings.modules.image._args_[0]
        assert list(backbone.img_size) == hw
        fd = model.objectives.modules.forward_dynamics
        assert list(fd.patch_pos_embed.grid_size) == rows_cols
        assert fd.losses.modules.foresight.cam_front_left.patches == patches
        assert (
            model.episode_builder.embeddings.modules.foresight.num_embeddings == patches
        )
        tokens = model.episode_builder.special_tokens.foresight.cam_front_left
        assert list(tokens._args_) == [patches]
        image = model.episode_builder.input_transform._args_[2].modules.image
        assert image._target_ == "rmind.preprocess.transform.LensTail"
        assert image.at == 1


def test_a_spec_off_the_patch_grid_fails_at_startup() -> None:
    config = _compose(f"{CT}pretrain_lens_400x224")
    OmegaConf.update(config, "preprocess.spec.ops.1.size", [400, 225])
    with pytest.raises(InterpolationResolutionError, match="whole number of 16x16"):
        OmegaConf.to_container(config.model, resolve=True)


def test_lens_tail_on_the_prefix_equals_the_full_chain() -> None:
    spec = lens.validate(_spec(size=[400, 224]))
    rng = np.random.default_rng(7)
    rgb = rng.integers(
        0, 256, (2, 1080, 1920, 3), dtype=np.uint8
    )  # the decoder's surface
    full = lens.Plan(spec).run_cpu(rgb)
    split = lens.split(spec, 1)
    prefix = split.prefix_plan().run_cpu(rgb)  # [2, 324, 576, 3] uint8: the frame cache
    tail = LensTail(spec, at=1)
    got = tail(torch.from_numpy(prefix).reshape(1, 2, 324, 576, 3))
    assert got.shape == (1, 2, 3, 224, 400)
    assert np.array_equal(got.reshape(2, 3, 224, 400).numpy(), full)
    with pytest.raises(ValueError, match="RGB8 frames"):
        tail(torch.zeros(1, 2, 320, 576, 3, dtype=torch.uint8))


def test_checkpoint_carries_the_bundle() -> None:
    preprocess = {"spec": SPEC_256, "cache": {"at": 1, "datasheet": "frames.md"}}
    callback = LensBundleCallback(preprocess, provenance={"frames": "x"})
    checkpoint: dict = {}
    callback.on_save_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    assert isinstance(checkpoint[KEY], str)
    record = check_checkpoint(checkpoint, SPEC_256)
    assert record["contract_sha256"] == lens.contract_sha256(
        lens.validate(dict(SPEC_256))
    )
    assert record["provenance"]["cache"] == "frames.md"
    assert record["provenance"]["frames"] == "x"
    callback.on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    callback.on_load_checkpoint(None, None, {})  # ty:ignore[invalid-argument-type]
    other = LensBundleCallback({"spec": _spec(size=[400, 224])})
    with pytest.raises(LensBundleError, match="contract mismatch"):
        other.on_load_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    with pytest.raises(LensBundleError, match="no lens bundle"):
        check_checkpoint({}, SPEC_256)


def test_runs_with_preprocess_get_the_bundle_callback() -> None:
    config = _compose(f"{CT}pretrain_lens")
    with_lens_bundle(config)
    with_lens_bundle(config)
    targets = [c._target_ for c in config.trainer.callbacks]
    assert targets.count(BUNDLE_CALLBACK) == 1
    assert config.trainer.logger._target_ == "rmind.preprocess.bundle.LensWandbLogger"
    default = _compose(f"{CT}pretrain")
    before = OmegaConf.to_yaml(default)
    assert OmegaConf.to_yaml(with_lens_bundle(default)) == before


def test_wandb_model_artifact_carries_lens_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    callback = LensBundleCallback({"spec": SPEC_256})
    checkpoint: dict = {"state_dict": {}}
    callback.on_save_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    path = tmp_path / "epoch=0.ckpt"
    torch.save(checkpoint, path)
    logged: list = []

    class Run:
        id = "run0"

        def log_artifact(self, artifact: Any, aliases: list) -> None:  # ruff: ignore[no-self-use]
            logged.append((artifact, aliases))

    class Logger(LensWandbLogger):
        @property
        def experiment(self) -> Any:
            return Run()

    logger = Logger(log_model="all")  # never starts a run: `experiment` is faked
    monkeypatch.setattr(
        "pytorch_lightning.loggers.utilities._scan_checkpoints",
        lambda *_: [(1.0, str(path), None, "latest")],
    )

    class Checkpointing:
        best_model_path = str(path)

    logger._scan_and_log_checkpoints(Checkpointing())  # ruff: ignore[private-member-access]
    ((artifact, aliases),) = logged
    assert set(artifact.manifest.entries) == {"model.ckpt", "lens.yaml", "README.md"}
    assert artifact.metadata["lens"]["contract_sha256"] == callback.contract_sha256
    assert aliases == ["latest", "best"]
    # a checkpoint without a bundle never reaches W&B
    torch.save({"state_dict": {}}, path)
    logger._logged_model_time.clear()  # ruff: ignore[private-member-access]
    with pytest.raises(LensBundleError, match="no lens bundle"):
        logger._scan_and_log_checkpoints(Checkpointing())  # ruff: ignore[private-member-access]


def _tiny_onnx(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import (  # ruff: ignore[import-outside-top-level]
        TensorProto,
        helper,
        numpy_helper,
    )

    weight = numpy_helper.from_array(np.arange(4096, dtype=np.float32), "w")
    node = helper.make_node("Add", ["x", "w"], ["y"])
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [4096])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4096])],
        [weight],
    )
    model = helper.make_model(graph)
    onnx.save(
        model,
        str(path),
        save_as_external_data=True,
        location="model.onnx.data",
        size_threshold=0,
    )


def test_onnx_keeps_its_bundle(tmp_path: Path) -> None:
    graph = tmp_path / "model.onnx"
    _tiny_onnx(graph)
    data = (tmp_path / "model.onnx.data").read_bytes()
    callback = LensBundleCallback({"spec": SPEC_256})
    record = lens.bundle.read(callback.entry())
    sidecar = embed_onnx(graph, record)
    write_bundle_dir(tmp_path, record, ["model.onnx", "model.onnx.data"], "t")
    assert (
        tmp_path / "model.onnx.data"
    ).read_bytes() == data  # external weights untouched
    assert lens.bundle.read_onnx(graph)["contract_sha256"] == record["contract_sha256"]
    lens.bundle.verify(graph, spec=lens.validate(dict(SPEC_256)))
    # a lost sidecar is refused only if the metadata is gone too; restore rewrites it
    sidecar.unlink()
    (tmp_path / "lens.yaml").unlink()
    lens.bundle.verify(graph)  # read from the ONNX metadata
    lens.bundle.restore(graph)
    assert sidecar.is_file()
    with pytest.raises(lens.bundle.BundleError, match="contract mismatch"):
        lens.bundle.verify(graph, spec=lens.validate(_spec(size=[400, 224])))


def test_export_refuses_checkpoints_without_or_with_another_bundle(
    tmp_path: Path,
) -> None:
    from rmind.scripts.export_d12_fm import (  # ruff: ignore[import-outside-top-level]
        model_bundle,
    )

    config = OmegaConf.create({"preprocess": {"template": "d12_v1_full"}})
    trained = tmp_path / "trained.ckpt"
    checkpoint: dict = {}
    LensBundleCallback(config.preprocess).on_save_checkpoint(None, None, checkpoint)  # ty:ignore[invalid-argument-type]
    torch.save(checkpoint, trained)
    record = model_bundle(trained, config, from_config=False)
    assert record is not None
    assert record["spec"]["legacy"] == "d12_v1_full"
    # no bundle: refused, unless the config's spec is adopted explicitly
    bare = tmp_path / "bare.ckpt"
    torch.save({}, bare)
    with pytest.raises(LensBundleError, match="no lens bundle"):
        model_bundle(bare, config, from_config=False)
    adopted = model_bundle(bare, config, from_config=True)
    assert adopted is not None
    assert "adopted" in adopted["provenance"]
    # the config's preprocessing was edited after training: refused
    edited = OmegaConf.create({"preprocess": {"template": "d12_v1"}})
    with pytest.raises(LensBundleError, match="contract mismatch"):
        model_bundle(trained, edited, from_config=False)
    # a run without preprocess (JPEG frames) exports without a bundle, but not a bundled model
    assert model_bundle(bare, OmegaConf.create({}), from_config=False) is None
    with pytest.raises(LensBundleError, match="has no `preprocess`"):
        model_bundle(trained, OmegaConf.create({}), from_config=False)


def test_finetune_lens_composes_with_preprocess() -> None:
    config = _compose(
        f"{CT}finetune_lens", "preprocess=yaak/control_transformer_400x224"
    )
    assert config.model._target_.endswith("load_from_wandb_artifact")
    assert out_hw(preprocess_spec(config.preprocess)) == [224, 400]


def test_model_transform_must_be_the_preprocess_spec() -> None:
    from rmind.preprocess.bundle import (  # ruff: ignore[import-outside-top-level]
        check_model_transform,
    )

    wide = {"spec": _spec(size=[400, 224]), "cache": {"at": 1}}
    square = {"spec": SPEC_256, "cache": {"at": 1}}
    model = torch.nn.Sequential(LensTail(wide["spec"], at=1))
    check_model_transform(model, wide)
    # a fine-tune whose pretrained transform is another spec
    with pytest.raises(LensBundleError, match="pretrained with"):
        check_model_transform(model, square)
    # the frames' split point differs
    with pytest.raises(LensBundleError, match=r"cache\.at"):
        check_model_transform(model, {**wide, "cache": {"at": 0}})
    # a model pretrained with the old torchvision transform: no LensTail at all
    with pytest.raises(LensBundleError, match="no LensTail"):
        check_model_transform(torch.nn.Sequential(torch.nn.Identity()), square)
