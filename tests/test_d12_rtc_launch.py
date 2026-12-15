import shutil
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from rmind.components.rtc_flow_head import TokenTimeFlowHead
from rmind.scripts.d12_fm_config import CAMERA_LAYOUTS
from rmind.scripts.export_d12_fm import checkpoint_export_safety
from rmind.scripts.train_d12_rtc import (
    SmokeCheckpointQuarantine,
    build_config,
    resolved_executable,
    warmstart,
)

if TYPE_CHECKING:
    import pytorch_lightning as pl


def test_provenance_executable_resolves_absolute_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: str(tmp_path / "git"))
    assert resolved_executable("git") == str((tmp_path / "git").resolve())


def test_provenance_executable_rejects_unapproved_command() -> None:
    with pytest.raises(ValueError, match="Only the fixed git and nvidia-smi"):
        resolved_executable("sh")


def test_provenance_executable_requires_installed_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="Required provenance executable"):
        resolved_executable("git")


def test_smoke_checkpoint_stays_quarantined_after_reload_and_default_export(
    tmp_path: Path,
) -> None:
    checkpoint = {"state_dict": {"weight": torch.ones(1)}}
    SmokeCheckpointQuarantine().on_save_checkpoint(
        cast("pl.Trainer", None), cast("pl.LightningModule", None), checkpoint
    )
    path = tmp_path / "renamed.ckpt"
    torch.save(checkpoint, path)
    metadata = torch.load(path, weights_only=True, map_location="meta")
    assert checkpoint_export_safety(metadata, requested_test_only=False) == {
        "test_only": True,
        "head_trained": False,
    }


@pytest.mark.parametrize(
    "metadata",
    [
        {"test_only": True},
        {"rtc_test_fixture": {"deployable": False}},
        {"rtc_test_fixture": {"head_trained": False}},
    ],
)
def test_each_quarantine_marker_survives_default_export(
    metadata: dict[str, object],
) -> None:
    assert (
        checkpoint_export_safety(metadata, requested_test_only=False)["test_only"]
        is True
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"test_only": "false"},
        {"rtc_test_fixture": []},
        {"rtc_test_fixture": {"deployable": 0}},
        {"rtc_test_fixture": {"head_trained": "true"}},
    ],
)
def test_malformed_quarantine_metadata_rejected(metadata: dict[str, object]) -> None:
    with pytest.raises(TypeError, match=r"must be (a mapping|boolean)|must be boolean"):
        checkpoint_export_safety(metadata, requested_test_only=False)


def test_legacy_export_and_explicit_test_only_behavior_remain_available() -> None:
    assert checkpoint_export_safety({}, requested_test_only=False) == {
        "test_only": False,
        "head_trained": None,
    }
    assert checkpoint_export_safety({}, requested_test_only=True)["test_only"] is True


@pytest.fixture
def baseline_config(tmp_path: Path) -> tuple[Path, DictConfig]:
    config = OmegaConf.create({
        "model": {
            "cameras": ["cam_fork"],
            "action_horizon": 50,
            "fm_head": {"_target_": "legacy.Head"},
            "optimizer": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.1},
            "action_mean": [0.1, 0.2, 0.3],
            "action_std": [0.4, 0.5, 0.6],
            "height_validity_mask": True,
        },
        "datamodule": {
            split: {"dataset": {"samples": {"inputs": {"job_dir": list(range(count))}}}}
            for split, count in (("train", 34), ("val", 4))
        },
        "trainer": {
            "precision": "bf16-mixed",
            "max_steps": 35000,
            "accumulate_grad_batches": 4,
            "logger": {"save_dir": "old"},
            "callbacks": [{}, {"dirpath": "old"}],
        },
        "paths": {"rbyte": {"cache": "old"}},
        "wandb": {"tags": ["fork_only"]},
    })
    OmegaConf.save(config, tmp_path / "resolved.yaml")
    return tmp_path, config


def test_config_preserves_dataset_normalization_and_optimizer_recipe(
    baseline_config: tuple[Path, DictConfig],
) -> None:
    baseline, original = baseline_config
    config = build_config(baseline, baseline / "output")
    assert config.datamodule == original.datamodule
    assert config.model.action_mean == original.model.action_mean
    assert config.model.action_std == original.model.action_std
    assert config.model.height_validity_mask
    assert config.model.optimizer.betas == original.model.optimizer.betas
    assert config.model.optimizer.weight_decay == original.model.optimizer.weight_decay
    assert config.model.optimizer.lr.hex() == (3e-5).hex()
    assert config.model.fm_head.time_embedding_mode == "native"
    assert "time_frequency" not in config.model.fm_head
    expected_max_prefix = 6
    assert config.model.fm_head.max_prefix == expected_max_prefix
    expected_action_horizon = 50
    assert config.model.fm_head.action_horizon == expected_action_horizon
    expected_fm_inference_steps = 5
    assert config.model.fm_inference_steps == expected_fm_inference_steps
    assert config.trainer.precision == "32-true"
    expected_max_steps = 35000
    assert config.trainer.max_steps == expected_max_steps
    expected_accumulate_grad_batches = 4
    assert config.trainer.accumulate_grad_batches == expected_accumulate_grad_batches
    assert OmegaConf.load(baseline / "resolved.yaml") == original


@pytest.mark.parametrize("failure", ["cameras", "horizon", "train_split", "val_split"])
def test_config_rejects_wrong_baseline(
    baseline_config: tuple[Path, DictConfig], failure: str
) -> None:
    baseline, config = baseline_config
    if failure == "cameras":
        config.model.cameras = ["cam_left_forward", "cam_right_forward"]
    elif failure == "horizon":
        config.model.action_horizon = 100
    else:
        split = "train" if failure == "train_split" else "val"
        config.datamodule[split].dataset.samples.inputs.job_dir.pop()
    OmegaConf.save(config, baseline / "resolved.yaml")
    message = {"cameras": "not a D12 camera layout", "horizon": "must be H50"}.get(
        failure, "whole-job split"
    )
    with pytest.raises(ValueError, match=message):
        build_config(baseline, baseline / "output")


def test_any_split_keeps_own_jobs_and_sets_lr_and_schedule(
    baseline_config: tuple[Path, DictConfig],
) -> None:
    baseline, config = baseline_config
    config.datamodule.train.dataset.samples.inputs.job_dir = ["sim-a", "sim-b"]
    config.datamodule.val.dataset.samples.inputs.job_dir = ["val-sim-a"]
    OmegaConf.save(config, baseline / "resolved.yaml")
    with pytest.raises(ValueError, match="whole-job split"):
        build_config(baseline, baseline / "output")
    steps = 15000
    built = build_config(
        baseline, baseline / "output", any_split=True, lr=1e-4, max_steps=steps
    )
    assert built.datamodule == config.datamodule
    assert built.rtc_own_split is True
    assert built.model.optimizer.lr.hex() == (1e-4).hex()
    assert built.trainer.max_steps == steps
    assert built.model.lr_scheduler.scheduler.num_training_steps == steps
    assert not build_config(baseline_config[0], baseline / "o2", any_split=True).get(
        "model", {}
    ).get("lr_scheduler")
    assert build_config(baseline, baseline / "o3", any_split=True).trainer.max_steps == (
        config.trainer.max_steps
    )


@pytest.mark.parametrize("layout", sorted(CAMERA_LAYOUTS))
def test_config_keeps_the_baseline_camera_layout(
    baseline_config: tuple[Path, DictConfig], layout: str
) -> None:
    baseline, config = baseline_config
    config.model.cameras = list(CAMERA_LAYOUTS[layout])
    config.wandb.tags.append(f"camera_layout:{layout}")
    OmegaConf.save(config, baseline / "resolved.yaml")
    built = build_config(baseline, baseline / "output")
    assert list(built.model.cameras) == list(CAMERA_LAYOUTS[layout])
    assert built.wandb.name == f"d12-rtc-native-{layout}-h50-fp32"
    assert list(built.wandb.tags).count(f"camera_layout:{layout}") == 1
    assert str(list(CAMERA_LAYOUTS[layout])) in built.wandb.notes
    assert baseline.name in built.wandb.notes


class TinyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.fm_head = TokenTimeFlowHead(4, 3, 8, channel_dim=16, num_layers=1)
        self.register_buffer("action_mean", torch.tensor([0.1, 0.2, 0.3]))
        self.register_buffer("action_std", torch.tensor([0.4, 0.5, 0.6]))


def test_warmstart_preserves_new_native_head_and_loads_every_shared_tensor() -> None:
    model = TinyPolicy()
    source = {
        name: value.clone()
        for name, value in model.state_dict().items()
        if not name.startswith("fm_head.")
    }
    source["encoder.weight"] += 3
    source["fm_head.old_mlp.weight"] = torch.ones(1)
    initial_head = {
        name: value.clone() for name, value in model.fm_head.state_dict().items()
    }
    audit = warmstart(model, source)
    assert audit["new_head_unchanged"]
    assert audit["all_shared_tensors_bitwise_equal"]
    assert audit["native_time_mode"] == "native"
    assert audit["ignored_source_head_keys"] == ["fm_head.old_mlp.weight"]
    torch.testing.assert_close(
        model.encoder.weight, source["encoder.weight"], atol=0, rtol=0
    )
    for name, value in model.fm_head.state_dict().items():
        torch.testing.assert_close(value, initial_head[name], atol=0, rtol=0)


@pytest.mark.parametrize("failure", ["missing", "extra", "shape", "normalization"])
def test_warmstart_rejects_partial_or_changed_shared_state(failure: str) -> None:
    model = TinyPolicy()
    source = {
        name: value.clone()
        for name, value in model.state_dict().items()
        if not name.startswith("fm_head.")
    }
    if failure == "missing":
        del source["encoder.bias"]
    elif failure == "extra":
        source["unexpected"] = torch.zeros(1)
    elif failure == "shape":
        source["encoder.bias"] = torch.zeros(3)
    else:
        source["action_std"] += 0.1
    with pytest.raises(
        ValueError,
        match=r"(Non-head state mismatch|Warmstart tensor shape mismatch|Action normalization changed)",
    ):
        warmstart(model, source)


def test_mlp_control_keeps_baseline_head_config(
    baseline_config: tuple[Path, DictConfig],
) -> None:
    baseline, config = baseline_config
    built = build_config(baseline, baseline / "output", head="mlp", lr=1e-4)
    assert built.model.fm_head == config.model.fm_head
    assert "fm_inference_steps" not in built.model
    assert built.rtc_head == "mlp"
    assert built.wandb.name.startswith("d12-ctrl-mlp-head-")
    assert build_config(baseline, baseline / "o2").rtc_head == "rtc"
    with pytest.raises(ValueError, match="head must be"):
        build_config(baseline, baseline / "o3", head="other")


def test_rtc_head_is_shared_between_fine_tune_and_from_scratch(
    baseline_config: tuple[Path, DictConfig],
) -> None:
    from rmind.scripts.d12_fm_config import RTC_FM_HEAD, RTC_FM_INFERENCE_STEPS

    baseline, _ = baseline_config
    built = build_config(baseline, baseline / "output")
    assert OmegaConf.to_container(built.model.fm_head) == RTC_FM_HEAD
    assert built.model.fm_inference_steps == RTC_FM_INFERENCE_STEPS
    head = TokenTimeFlowHead(**{k: v for k, v in RTC_FM_HEAD.items() if k != "_target_"})
    assert head.max_prefix == RTC_FM_HEAD["max_prefix"]
